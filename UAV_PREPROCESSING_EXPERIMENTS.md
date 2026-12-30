# UAV Preprocessing Experiment Registry

**Scope:** high-resolution UAV imagery for building-level post-hurricane damage classification  
**Owner:** Miguel Ángel  
**Created:** 2026-07-30  
**Latest recorded review:** 2026-10-21

This document is the single source of truth for UAV preprocessing decisions. Every candidate must be documented here before it enters the final pipeline. After each experiment, add the quantitative results, one representative image, and a final `KEEP` or `REJECT` decision.

## Current decisions at a glance

**Keep ordinary YOLOv8n segmentation at 160 × 160 (R160) as the development
reference.** The model with the highest macro F1 missed more severely damaged
buildings. No reviewed alternative has replaced the reference. The latest
comparison covered here is the [21 October 2026 RTMDet review](docs/preprocessing/uav_rtmdet_split_seed17_results.md).

### What goes into the model

1. Use the original building polygon and its tight bounding box with **0% extra
   context**. Reject a crop only when **more than 50%** of the building is
   alpha-invalid. Keep valid dark pixels. Fill invalid RGB pixels with black
   and exclude invalid pixels from mask loss.
2. Preserve aspect ratio, pad symmetrically with black and resize to 160 × 160.
   Use bilinear interpolation for RGB and nearest neighbor for alpha and masks.
   Divide RGB values by 255. Use no extra enhancement, intermediate ground sampling
   distance conversion or training augmentation.
3. The [five-seed confirmation](docs/preprocessing/yolov8_uav_r160_flips_five_seed_confirmation.md)
   retained R160 over the historical 96-pixel detector and rejected horizontal
   and vertical flips **within known sources**. The earlier small CNN has its
   own resolution decision. See the [full preprocessing table](#frozen-uav-development-pipeline).

### How the reference compares

Each of five folds held out one complete orthomosaic. Each of the 3,242
development buildings contributed once per method. The table uses **pooled**
results at seed 17, epoch 30 and confidence 0.50. Severe means major damage or
destroyed. There were 757 severe buildings.

| Method | Macro F1 | Severe recall | Severe misses |
|---|---:|---:|---:|
| YOLOv8n R160 | 0.42358 | 64.07% | 272 |
| YOLO with MobileNet | 0.51657 | 59.58% | 306 |
| YOLO with DINOv3 | 0.44302 | 42.27% | 437 |
| RTMDet | 0.46291 | 56.01% | 333 |

The [MobileNet hybrid](docs/preprocessing/uav_hybrid_five_orthomosaics_seed17_results.md#whole-set-results)
missed 34 more severe cases than YOLO. [RTMDet](docs/preprocessing/uav_rtmdet_split_seed17_results.md#whole-set-results)
missed 61 more while reducing false severe alerts from 597 to 369.
The [fixed 0.20 correction](docs/preprocessing/uav_hybrid_selective_margin_seed17_results.md)
failed its joint objective and was rejected for this seed.

### What remains open

- Decide how to weigh macro F1, severe misses, false alerts and training cost.
  RTMDet and the [severe union](docs/preprocessing/uav_hybrid_severe_union_seed17_results.md)
  still await scientific decisions. A completed run alone does not select a model.
- Resolve annotation quality and the limits of transfer. Three orthomosaics
  come from Ian. [Holding out a source](docs/preprocessing/yolov8_uav_orthomosaic_looo.md)
  cannot establish performance on an unseen hurricane. **Hurricane Laura stays
  sealed** until the final protocol is fixed.

Use the [study index](docs/experiments.md) for individual results, the
[reviewed decisions](reports/decisions.json) to interpret earlier pending
labels and the [run log](#experiment-run-log) for chronology.

## Decision rules

A step is retained only when it has a dataset-specific hypothesis, a controlled comparison against the same baseline, a consistent quantitative or operational benefit, no unacceptable regression in minority classes, and visual evidence of its effect.

Decision labels:

- `KEEP`: include in the frozen UAV pipeline.
- `REJECT`: exclude because it degrades performance, adds no meaningful benefit, or adds unnecessary complexity.
- `PENDING`: not evaluated yet.
- `NEEDS FULL DATA`: promising on subsets but not confirmed on the complete development set.
- `BLOCKED`: required data or code is unavailable.

A step that leaves results effectively unchanged should normally be rejected.

## Experimental protocol

Unless explicitly stated otherwise, all comparisons must use the same grouped train/validation/test manifests, model, pretrained weights, optimizer, scheduler, epoch budget, seeds, and metrics.

1. Test on stratified 10% data.
2. Re-test viable candidates on stratified 20% and 30% data.
3. Confirm only the strongest candidates on the full development set with at least three seeds.
4. Never use the reserved unseen disaster event for preprocessing selection.
5. Apply random augmentation to training data only.
6. Compute dataset statistics from training data only.

Required metrics:

- macro F1 and weighted F1;
- balanced accuracy;
- per-class precision, recall, and F1;
- confusion matrix;
- ordinal MAE when using ordered damage labels;
- training/inference cost when materially affected.

### Cross-event protocol amendment — 2026-08-03

The four-orthomosaic boundary used by UAV-P04 through UAV-A04 separates
buildings, orthomosaics, and duplicate groups, but both training and evaluation
contain Hurricane Ian and Hurricane Ida. It measures cross-orthomosaic
development transfer, not transfer to an unseen disaster event.

Before any ambiguous augmentation is reconsidered, follow `UAV-XE-01`:

- use at least three independent development events;
- leave one complete development event out in each outer fold;
- declare and seal a separate final-test event before selection;
- apply deterministic preprocessing to both roles and random augmentation to
  training only;
- treat event, not individual building, as the highest-level independent unit;
- use `NEEDS FULL DATA` for promising but inconclusive results instead of
  forcing every comparison into `REJECT`;
- do not require a candidate to win every individual seed.

The amendment is prospective. It does not change historical measurements or
silently reintroduce a rejected step. See
`docs/preprocessing/uav_cross_event_validation_protocol.md`.

### Cross-event data update — 2026-08-04

Miguel approved only Hurricane Idalia's two UAS orthomosaics as additional
development data. The expanded manifest has 1,256 buildings across Ian, Ida,
and Idalia and passes the cross-event grouping audit after visual rejection of
two pHash false positives. Idalia is an explicit custom-development override
of the publisher's official `Test` directory; this project therefore does not
claim an untouched official-Test benchmark under this protocol.

At that date, the protocol remained `NEEDS FULL DATA` because no final event
was declared and Idalia had only 2 `destroyed` examples. Phase 3 subsequently
resolved the declaration requirement, but not Idalia's minority support. A
minimum of 20 examples per held-out event/class cell is required because fewer
samples cannot resolve the 0.05 minority-recall guardrail. Hurricane Michael
was excluded from scope due to its approximately 26 GB download and was not
downloaded, inspected, or designated as final test.

### Final-event seal update — 2026-08-05

Miguel confirmed Hurricane Laura as the final event. The pinned official
catalogue establishes two paired sUAS imagery/annotation sources, and all
current development manifests pass a fail-closed guard against the normalized
event name and both source identifiers. No Laura source file was downloaded
or opened, and no class distribution or metric was inspected.

The official dataset card automatically exposed an aggregate event summary
and one annotation-schema example after Laura had already been selected
provisionally. This is recorded as a limitation: the holdout remains free of
source-data and modelling use, but is not perfectly metadata-blind. Laura is
also in the publisher's `Train` partition, so it is a custom project-level
final holdout rather than the publisher's untouched official `Test` split.

`UAV-XE-01` remains `NEEDS FULL DATA` solely because Idalia's two `destroyed`
examples do not satisfy the predeclared 20-example minority-class requirement.

### Full-registry YOLO reevaluation amendment — 2026-08-11

Miguel approved a new YOLOv8 reevaluation of every image or modality treatment
in the `UAV-P0X`, `UAV-A0X`, and `UAV-M0X` families that historically ended
as `REJECT`, `NEEDS FULL DATA`, `PENDING`, or `BLOCKED`. This includes rejected
alternatives inside UAV-P04 and UAV-P06 even though those families retained a
`KEEP` reference. It also includes registered variants that were stopped by a
pretraining gate, deferred conditionally, or never executed.

The scope also carries forward the preprocessing confirmations
`UAV-A02-XE-01`, `UAV-A03-XE-01`, and `UAV-A04-XE-01`, plus the already
completed three-seed YOLO candidates `Y8-UAV-R160` and `Y8-UAV-M10`. The
cross-event confirmations add no new image transform; R160 and M10 must reuse
their existing results after equivalence checks and receive only the missing
finalist seeds if promoted.

This amendment does not erase or relabel the historical CNN decisions above.
Every new result must use a separate YOLO experiment identifier and report the
old and new evidence side by side. A historical `REJECT` remains excluded from
the active pipeline unless the new controlled YOLO evidence supports a later
explicit `KEEP` decision.

UAV-P01 is not reopened: alpha validity remains a mandatory safeguard in every
comparison. UAV-P00 may be tested only as an additional dark-pixel exclusion
rule on top of UAV-P01, never as a replacement for alpha validity. The 0%
UAV-P04 crop and 96x96 UAV-P06 input remain reference controls even while
their rejected alternatives are reevaluated.

On 2026-08-13 Miguel changed the execution priority to one logical candidate
per chat and deferred `Y8-UAV-P00-DARK35` because the historical dark-RGB
heuristic is not sufficiently relevant to the active research question. This
does not erase its historical `REJECT` decision or its audited population
effect. It remains in the 67-row registry with
`DEFERRED_BY_OWNER_PRIORITY_NOT_IN_ACTIVE_PHASE11_QUEUE`, and the study must
not claim that every historical candidate was rerun. UAV-P01 remains fixed;
the first active candidate is `Y8-UAV-P02-AUTOCONTRAST`. No later candidate may
be prepared automatically before the current candidate is closed and reviewed
with Miguel.

### Individual P02 no-training audit — 2026-08-13

Miguel approved reproducing the historical ordering for
`Y8-UAV-P02-AUTOCONTRAST` while preserving the frozen B00 renderer as the exact
control. The native UAV-P01-filled crop determines Pillow cutoff-0
per-channel RGB lookup tables before reduction; those tables are applied to
the existing B00 96x96 pixels, followed by restoration of alpha-invalid black.
This prevents GeoTIFF overview selection or another resize path from becoming
a second changed variable.

The candidate-specific audit passes all 3,242 buildings: 2,270 TRAIN and 972
VALIDATION across five sources. Pillow parity and determinism failures are
zero. Every B00 image, validity, and label hash passes; labels, boxes, masks,
validity, building decisions, and split groups remain unchanged. Invalid RGB
stays black, augmentation remains zero, and Hurricane Laura has zero
references and zero source reads. The real Ultralytics 8.4.104 loader also
passes on the same 20 TRAIN visual cases and one VALIDATION case from each of
the 20 source/class cells without loading a model.

P02 changes 2,928/3,242 crops. The median fraction of changed valid pixels is
100%, but the median per-sample mean absolute RGB change is only 1.77/255.
Across the 757 `major damage` and `destroyed` buildings, the corresponding
median is 1.55/255 and the mean luminance-standard-deviation increase is
1.40. Stronger outliers remain a severe-class monitoring risk, not evidence
of benefit. The historical CNN `REJECT` is preserved and no YOLO decision has
been made.

No model, epoch, candidate metric, download, installation, external service,
P03 preparation, or final-event data was used. P02 is now
`PASS_NO_TRAINING_GATES_NEEDS_TIMING_EPOCH_AUTHORIZATION`. A separate approval
is required for exactly one timing epoch, whose metrics are prohibited for
selection. A later scientific run would require another separate approval.
Evidence is in
`docs/preprocessing/yolov8_uav_phase11_p02_autocontrast.md` and
`reports/yolov8_uav/Y8-UAV-P02-AUTOCONTRAST/`.

### Individual P02 timing gate — 2026-08-13

Miguel separately authorized exactly one P02 timing epoch. The registered
profile ran on all 2,270 TRAIN and 972 VALIDATION buildings with the frozen
B00 weights, input size 96, batch 16, CPU, seed 17, zero extra augmentation,
and one checkpoint. The measured epoch including validation and checkpoint
writing took 143.549 seconds; the 30-epoch protocol projection is 71.7745
minutes. All timing safety checks pass, with zero Laura references or reads.

Ultralytics emitted routine one-epoch metrics to the local console, but they
were not extracted, interpreted, compared, or used for selection. No
scientific result exists and the historical CNN `REJECT` remains unchanged. The current YOLO state is
`TIMING_EPOCH_PASS_NEEDS_SCIENTIFIC_AUTHORIZATION`; a separate approval is
required before the 30-epoch seed-17 run. P03 remains locked.

### Individual P02 scientific seed-17 result — 2026-08-14

Miguel separately authorized exactly one 30-epoch scientific run of
`Y8-UAV-P02-AUTOCONTRAST` with seed 17. It completed all 30 epochs and all 570
registered checkpoint/threshold comparisons on the same 972 validation
buildings. Epoch 9 and confidence threshold 0.45 were selected. The run reused
the exact B00 phase-7 evaluation masks only after verifying all 972 registered
file hashes. P02 was applied to both TRAIN and VALIDATION, while geometry,
labels, validity, population, split, and the sealed Laura barrier stayed fixed.

Against B00 seed 17, equal-source macro F1 changes 0.50408 → 0.50306
(−0.00102), inside the frozen ±0.01943 baseline-variation boundary. Pooled
macro F1 falls 0.62635 → 0.57290, weighted F1 0.64523 → 0.58669, and balanced
accuracy 0.63126 → 0.59761. Building coverage improves 0.96811 → 0.98251 and
ignore-aware mask mAP50–95 is essentially unchanged, 0.38051 → 0.38108.

The severe-class guardrail is the main warning. `major damage` recall falls
0.48551 → 0.36232, exceeding the allowed 0.05 drop; `destroyed` recall rises
slightly 0.76667 → 0.77778; and dangerous false negatives increase 77 → 94.
Only one of five sources improves its macro F1. The candidate therefore fails
the strong-improvement rule. It cannot be called a large-deterioration
`REJECT` under the preregistered rule because the primary equal-source decline
does not exceed normal B00 seed variation. The explicit one-seed decision is
`NEEDS FULL DATA — INCONCLUSIVE`, never `KEEP`. The historical CNN `REJECT`
remains preserved. P02 is closed pending Miguel's review; no further seed or
P03 work is authorized.

### Individual P03 definition decision — 2026-08-14

Miguel closed the P02 review and authorized no-training preparation of
`Y8-UAV-P03-MEDIAN3`. He approved the `B00_ISOLATED_96` definition: apply
OpenCV `medianBlur(..., 3)` directly to the frozen 96x96 B00 `uint8` pixels,
then restore UAV-P01 alpha-invalid pixels to black. TRAIN and VALIDATION use
the same deterministic preprocessing, with zero augmentation.

This choice keeps geometry, resampling, padding, labels, validity, population,
and splits fixed, so denoising is the only changed variable. It intentionally
differs from the historical CNN ordering, which filtered the native crop
before resizing. The 96x96 kernel covers a larger physical area and is
therefore a stronger smoothing treatment; this limitation must accompany any
later result. The old shared Pillow visual is not exact evidence and is
superseded for P03.

Only the full static and real-loader audits are authorized. No timing epoch,
scientific training, later seed, or P04 preparation is authorized. Evidence
and reproduction commands are in
`docs/preprocessing/yolov8_uav_phase11_p03_median3.md`.

The reevaluation uses the frozen full development set (2,270 TRAIN and 972
VALIDATION buildings across five sources), clean validation, an initial paired
seed 17 for every trainable candidate, and the sealed Laura barrier. Seeds 29
and 43 are not automatic: they remain available for future confirmation of
promising or inconclusive candidates after Miguel reviews the one-seed screen.
Seeds 59 and 71 are reserved for eventual finalists. Exact historical
transformations must be reproduced: cumulative UAV-A02 variants must not be
replaced by isolated contrast/brightness tests, and UAV-A03 must move the
source window rather than the already rendered model canvas.

One seed cannot produce `KEEP`. Before viewing any candidate result, use the
existing B00 seeds 17/29/43 to preregister numerical boundaries for a large
improvement, a large deterioration, and an inconclusive change. A large
improvement remains `NEEDS FULL DATA — STRONG IMPROVEMENT`; a small or
ambiguous change becomes `NEEDS FULL DATA — INCONCLUSIVE`. A large adverse
change may become `REJECT` only when it exceeds normal baseline seed variation
and does not represent a beneficial severe-class tradeoff. Preserve the 0.05
maximum recall-drop guardrail for `major damage` and `destroyed`.

The earlier `Y8-UAV-P11-PRETRAIN` five-variant preparation is therefore a
superseded technical pilot. Its visual, validity, geometry, and timing checks
remain useful implementation evidence, but its one-epoch metrics are
prohibited and its configured sequence is not authorized for scientific
training. The complete matrix and execution gates are specified in the local
YOLO execution plan.

### Individual P04 masked-building preparation — 2026-08-14

Miguel authorized preparation of the next single logical candidate,
`Y8-UAV-P04-MASK`. It keeps the frozen B00 96x96 renderer, original released
polygon, alpha validity, population, roles, labels, boxes, masks, RGB/255
normalization, and zero augmentation. The only treatment is to set every B00
pixel outside the released polygon to black in both TRAIN and VALIDATION,
followed by restoration of alpha-invalid black.

The candidate tests whether incidental exterior context creates background
shortcuts. Its principal risk is removal of debris, flooding, displaced
materials, vegetation, and neighboring-damage evidence needed for `major
damage` and `destroyed`. The definition is exactly equivalent to registered
`Y8-UAV-P09-BLACK`, but no other P04 or P09 candidate is advanced.

The hash-verified frozen YOLO label is the mask geometry source of truth and
Pillow 12.3.0 is frozen as the rasterizer for this repetition. A preparation
diagnostic found 62/3,242 labels whose reconstructed masks contain 1--4 more
boundary pixels than the polygon-pixel count stored by the earlier dataset
build environment. This does not change any label, box, target, RGB image,
split, or building. The no-training report must retain the count explicitly as
a known boundary-rasterization diagnostic.

The v1 full-population static audit passed, but the first real-loader attempt
failed on the first TRAIN comparison before completing the loader gate.
Ultralytics had resampled the original label to 1,000 float32 points before
P04, changing 146 boundary pixels in that case relative to the exact frozen
label. V2 now reads and caches the hash-frozen YOLO label directly. The failing
case has zero RGB mismatches after the correction and unchanged targets. The
clean v2 static audit now passes all 3,242 cases and the real loader passes 20
TRAIN plus 20 VALIDATION cases with targets bit-exact to B00. Building RGB is
preserved exactly, exterior nonblack pixels fall to zero, and Laura
references/reads remain zero.

Miguel separately authorized exactly one seed-17 timing epoch on the frozen
2,270 TRAIN / 972 VALIDATION population. Automatically emitted trainer metrics
are prohibited for extraction, comparison, interpretation, or selection.
Attempt 01 stopped after opening the local weights but before any epoch, batch,
training directory, checkpoint, or timing metric because the shared runner
omitted the P04 family from its deterministic-validation allowlist and profile
validator dispatch. The exact integration is corrected and all 48 relevant
tests plus the 3,242-sample preflight pass, without changing the candidate
method. The failed timing authorization is consumed. On 2026-08-15 Miguel
explicitly chose to skip another timing attempt and authorized exactly one
30-epoch seed-17 P04 v2 scientific comparison against B00. The
candidate-specific duration was unknown before execution. It completed in
37.08 wall-clock minutes with all checks passing and the formal decision
`NEEDS FULL DATA — INCONCLUSIVE`. Equal-source macro F1 changes -0.00389,
pooled macro F1 -0.02504, combined severe recall +0.04386, and dangerous false
negatives -10. Four of five sources improve slightly, but Kennedy falls
-0.05777. Later seeds, later P04 preparation, download, installation, external
service, and Hurricane Laura access remain unauthorized. The gate and failure
record are documented in
`docs/preprocessing/yolov8_uav_phase11_p04_mask.md`.

### Full-registry pretraining preparation — 2026-08-11

`Y8-UAV-REGISTRY-REPEAT-v1` now contains 67 logical rows across 16 families.
Before any candidate result, B00 seeds 17/29/43 froze a maximum observed
equal-source macro-F1 range of 0.01942754. A seed-17 candidate must strictly
exceed +0.01942754, pass the source and severe-class gates, and pass every
safety audit to receive `NEEDS FULL DATA — STRONG IMPROVEMENT`. Changes inside
the closed interval [−0.01942754, +0.01942754] remain
`NEEDS FULL DATA — INCONCLUSIVE`. One seed still cannot produce `KEEP`.

The local inventory confirms all five RGB sources, 3/5 alignment sources
covering 1,680/3,242 effective buildings, GSD from 3.08 to 12.70 cm/pixel, and
zero locally matched DSM sources. The registered P07 2–6 cm/pixel augmentation
does not cover the 12.70 cm/pixel Idalia source. Miguel approved repeating the
historical 2–6 cm/pixel range without widening it; the Idalia mismatch is an
explicit limitation. M01 remains `BLOCKED_NO_LOCAL_MATCHED_DSM`, and no DSM
download is authorized.

The historical P00 rule would exclude 17/3,242 buildings, including 13 TRAIN
and 4 VALIDATION rows. Miguel approved excluding the 13 TRAIN rows while
retaining all 972 validation buildings in the coverage denominator. Each of
the four filtered validation buildings counts as missed, including as a
dangerous false negative when its true label is `major` or `destroyed`.
Retained-subset metrics are secondary only. Exact equivalence allows the
existing M10 runs to represent both P04 +10% and P05 buffer +10%, and the
pinned YOLOv8 processor is equivalent to the existing RGB/255 B00 control.
That P00 evaluation rule is now retained only as reproducibility metadata:
Miguel deferred the candidate from the active phase-11 queue on 2026-08-13.

Full-TRAIN geometry gates close six candidates as YOLO-specific `REJECT`
without training: A01 continuous ±15° and ±40°, A03 source-window translation
±5% and ±10%, and A04 centered zoom ±10% and ±20%. A03 ±2% and A04 ±5% pass
their geometry gates but have not been trained. The conservative projection is
82.81 minutes for a generic 96 px candidate and 244.62 minutes for 256 px, so
every remaining 96 px run requires separate time approval and 256 px or larger
is blocked by the approximately four-hour stop rule.

Evidence is documented in
`docs/preprocessing/yolov8_uav_phase11_registry_preparation.md` and
`reports/yolov8_uav/Y8-UAV-REGISTRY-REPEAT-v1/`. Local source-image sheets
remain under `outputs/local_context/` and must not be committed. No scientific
phase-11 training, download, dependency installation, final-event reference,
or final-event source read occurred during this preparation.

### TRAIN-only parameter proposals — 2026-08-11

`Y8-UAV-P11-PARAMETER-PROPOSALS-v1` audited all 2,270 TRAIN buildings and no
VALIDATION or final-event sample. For P09, the preregistered exterior-detail
rule recommends Gaussian radius 3.0 px: it reduces median exterior gradient
energy by 64.22% overall and at least 58.57% in every source, while preserving
building pixels exactly. The exterior attenuation rule selects multiplier
0.50, which produces median luminance ratio 0.5000. Miguel approved and froze
both definitions.

For A03, the proposed adaptive source-window sampler chooses among eight
directions and samples only up to the building- and direction-specific maximum
that preserves 90% or 80% of B00-visible polygon evidence. The complete TRAIN
audit meets those bounds by construction; the median directional maximum is
14.35% for crop90 and 21.87% for crop80. Miguel approved and froze both
definitions. During exact implementation, Miguel additionally approved a
single-polygon safety prefix after the audit found that a shifted window can
split a concave target. It limits 1/18,160 crop90 direction cells and 5/18,160
crop80 cells, leaves the 90%/80% thresholds unchanged, and excludes no
building.

For A05, two deterministic train-only linear cast-shadow families are
proposed: 10–25% building coverage with transmission 0.70–0.85 and edge radius
2–4 px, and 25–50% coverage with transmission 0.55–0.75 and edge radius 3–6
px, each applied with probability 0.5. Miguel approved and froze both synthetic
definitions. The dark-region proxy varies materially
by source and class and cannot identify real shadows. Therefore the
observed-condition row remains `BLOCKED_PROXY_CANNOT_IDENTIFY_REAL_SHADOWS`.

The numerical definitions, minority-class summaries, and visual limitations
are documented in
`docs/preprocessing/yolov8_uav_phase11_parameter_proposals.md`. Exact trainer
integration and the no-training implementation audit pass for all six
variants; see
`docs/preprocessing/yolov8_uav_phase11_frozen_implementation.md`. No timing
epoch or scientific training is authorized.

## Visual evidence convention

Every completed step must include at least one raw-versus-transformed comparison. Store figures under:

```text
docs/assets/uav-preprocessing/
```

Use these filenames:

```text
<STEP-ID>_visual-comparison.png
<STEP-ID>_metric-comparison.png
<STEP-ID>_confusion-matrix.png
```

The visual comparison must use the same samples across variants and include relevant classes or failure modes.

## Mandatory leakage controls

These are evaluation requirements, not optional ablations:

- keep the same building, orthomosaic, flight/sequence, duplicate cluster, and disaster event inside one split;
- detect exact and perceptual near-duplicates before splitting;
- restrict augmentation to training data;
- keep the final test event frozen until preprocessing and model selection are complete.

### Pending-preprocessing closure audit — 2026-09-01

Miguel authorized a no-training audit of all pending preprocessing candidates
after the five-seed R160/flips closure. The audit reviewed the frozen 67-row,
16-family phase-11 matrix and all later completed evidence. It loaded zero
models, started zero epochs, created zero candidate metrics, used no external
service and retained Hurricane Laura at 0 references / 0 source reads.

The primary proposal is to prepare, without training, an R160-controlled
version of `Y8-UAV-P07-GSD03`. Source GSD spans 3.0847–12.7000 cm/pixel, so
physical-scale variation is the strongest remaining image-specific
hypothesis. Before any timing, the audit must prove that the two-stage 3 cm
renderer changes physical-scale handling rather than merely adding redundant
interpolation to R160. Moving the registered control from B00-96 to R160 is a
proposed methodology update and is not authorized by this audit.

The only optional secondary proposal is seeds 29/43 for
`Y8-UAV-A05-SHADOW10-25-R160`. Seed 17 improves both severe recalls and
reduces dangerous false negatives by 10, but equal-source macro F1 changes
-0.01129, Ft Myers -0.08545, building coverage -0.03704 and Dice -0.03354.
This is therefore a safety-stability question, not the strongest primary
performance candidate.

All other rows are recommended for closure, deferral or continued blocking
because they are already rejected/reused, repeat a failed mechanism, lack
matched data, exceed cost/safety gates, mismatch YOLO's frozen pretrained
normalization, or are evaluation diagnostics rather than preprocessing. At
the time this was only a recommendation. Miguel subsequently approved the
reduction on 2026-09-01 after the GSD03-R160 audit; that later owner action
does not rewrite the historical authorization boundary of this audit.

Evidence:
`docs/preprocessing/yolov8_uav_pending_preprocessing_audit.md` and
`reports/yolov8_uav/Y8-UAV-PENDING-PREPROCESSING-AUDIT-v1/audit.json`.

### P07 GSD03-R160 no-training closure — 2026-09-01

Miguel approved the proposed R160-controlled preparation without timing or
training. The candidate-specific audit applied the exact two-stage question
to all 3,242 frozen buildings: resample the native crop to 3 cm/pixel, then
fit the same crop to the exact R160 content geometry.

The result is `REJECT_NO_TRAINING_REDUNDANT_PHYSICAL_SCALE_AND_INTERPOLATION_ONLY`.
The intermediate target is reached within 0.3922% rounding error, but the
final physical scale differs from R160 by exactly 0 for all buildings. There
are zero geometry, label or validity changes. RGB changes in every image
because of the extra interpolation (mean changed-pixel fraction 57.55%, mean
absolute difference 0.833/255), which is not a physical-scale treatment.
Steinhatchee is first upsampled from 12.70 to 3 cm/pixel and then generally
downsampled to R160; this cannot restore native detail.

Models, timing epochs, scientific epochs, model-quality metrics, external
accesses and Laura references/source reads are all 0. Miguel subsequently
selected the broader scope reduction and did not select the optional A05
follow-up.

Evidence:
`docs/preprocessing/yolov8_uav_p07_gsd03_r160_audit.md` and
`reports/yolov8_uav/Y8-UAV-P07-GSD03-R160/no_training_audit.json`.

## Candidate summary

| ID | Candidate | Type | Priority | Status | Decision | Main source |
|---|---|---|---:|---|---|---|
| UAV-P00 | Dark-pixel invalid-image heuristic | Deterministic | Complete | Complete | `REJECT` | Internal UAV audit |
| UAV-P01 | Alpha validity filtering and invalid-region fill | Deterministic | 1 | Complete | `KEEP` | Internal UAV audit |
| UAV-P02 | Global auto-contrast | Deterministic | Complete | Complete | `REJECT` | Internal ablation |
| UAV-P03 | Median 3×3 denoising | Deterministic | Complete | Complete | `REJECT` | Internal 10/20/30% ablation |
| UAV-P04 | Building ROI and context margin | Deterministic | 1 | Complete | `KEEP` 0% bounding box | Focused four-orthomosaic classifier tie-break |
| UAV-P05 | Polygon alignment and buffer | Deterministic | 1 | Complete | Historical classifier `REJECT` for correction/buffer; retain original polygon; current oracle is additionally coverage-blocked | Manzini et al. (2024–2026); controlled four-orthomosaic audit |
| UAV-P06 | Input resolution, aspect ratio, padding, interpolation | Deterministic | 1 | Complete | YOLO `KEEP` R160 after five seeds; historical small-CNN reference remains `KEEP` 96×96 | Corley et al. (2024); controlled TRAIN-30% size screen; paired YOLO confirmation |
| UAV-P07 | GSD normalization and scale robustness | Deterministic / augmentation | 1 | Complete under approved scope reduction | GSD03-R160 `REJECT` as scale-redundant interpolation; retain direct R160; other rows scope-closed | Manzini et al. (2025–2026); full 3,242-building equivalence audit |
| UAV-P08 | RGB normalization matched to pretraining | Deterministic | 1 | Complete under approved scope reduction | Retain native RGB/255 processor; alternatives not empirically rejected, but scope-closed | Corley et al. (2024); LADI v2; pinned Ultralytics source audit |
| UAV-P09 | Exterior treatment for masked buildings | Deterministic | 2 | Complete under approved scope reduction | Tested black/attenuated rows excluded; retain unchanged exterior; remaining rows scope-closed | Dataset-specific hypothesis; paired YOLO seed-17 evidence |
| UAV-A01 | Flips and rotations | Train-only augmentation | 1 | Complete | Historical `REJECT`; YOLO/R160 H/V flips `REJECT` after five seeds; ROT3 closed inconclusive | Fan (2026); controlled TRAIN-30% audit; paired YOLO/R160 confirmation |
| UAV-A02 | Brightness, contrast, gamma, saturation | Train-only augmentation | 2 | Complete | `REJECT`; retain none | Fan (2026); controlled TRAIN-30% audit |
| UAV-A03 | Translation and crop jitter | Train-only augmentation | 1 | Complete | `REJECT`; retain none | UAV-P05 alignment audit; controlled TRAIN-30% screen |
| UAV-A04 | Zoom and resolution degradation | Train-only augmentation | 1 | Complete | `REJECT`; retain none | TRAIN-only geometry/GSD audit; controlled TRAIN-30% screen |
| UAV-A05 | Synthetic shadows | Train-only augmentation | 2 | Complete under approved scope reduction; later seeds unrun | Formal one-seed `NEEDS FULL DATA — INCONCLUSIVE`; operationally scope-closed without `REJECT` | Fan (2026); paired YOLO/R160 seed-17 evidence |
| UAV-A07 | Mild Gaussian noise | Train-only augmentation | 1 | Closed by owner after seed 17 | Formal `NEEDS FULL DATA — LARGE DETERIORATION`; operational `REJECT`, no later seed | Advisor request; TRAIN-only dataset audit; paired YOLO/R160 seed-17 result |
| UAV-M01 | DSM height and slope channels | Additional modality | 3 | No matched local data | `BLOCKED`, not rejected; 0/5 RGB sources have matched local DSM | Dataset-specific hypothesis; phase-11 source inventory |
| UAV-XE-01 | Leave-one-development-event-out selection protocol | Evaluation protocol | 1 | Three-event diagnostic ready | `NEEDS FULL DATA` | Internal external-validity audit |
| UAV-A02-XE-01 | Cross-event confirmation of brightness + contrast | Confirmation | 1 | Final event sealed; awaiting minority support | `NEEDS FULL DATA` | UAV-XE-01 |
| UAV-A03-XE-01 | Cross-event confirmation of ±5% translation | Confirmation | 1 | Final event sealed; awaiting minority support | `NEEDS FULL DATA` | UAV-XE-01 |
| UAV-A04-XE-01 | Cross-event confirmation of ±5% zoom | Confirmation | 1 | Final event sealed; awaiting minority support | `NEEDS FULL DATA` | UAV-XE-01 |

# Completed decisions

## UAV-P00 — Dark-pixel invalid-image heuristic

**Hypothesis:** crops with many near-black pixels may be unusable.

**Finding:** the rule confused valid dark structures/backgrounds with nonexistent orthomosaic regions. Approximately 34% of crops had more than 1% very dark pixels, while only a small fraction was genuinely unusable.

**Image:** pending migration to `docs/assets/uav-preprocessing/UAV-P00_visual-comparison.png`.

**Decision:** `REJECT`. RGB darkness is not a reliable validity mask.

## UAV-P01 — Alpha validity filtering and invalid-region fill

**Status:** `COMPLETE`

**Decision:** `KEEP`

**Hypothesis:** GeoTIFF alpha distinguishes unavailable imagery from valid
dark RGB pixels.

**Development corpus:** 690 eligible UAV buildings from Hurricane Ian and
Hurricane Ida. The frozen split contains 414 train, 138 validation, and
138 test buildings.

### TRAIN findings

| Check | Result |
|---|---:|
| More than 1% valid dark pixels | 144 / 414 (34.78%) |
| More than 10% valid dark pixels | 3 / 414 (0.72%) |
| Any polygon alpha no-data | 15 / 414 (3.62%) |
| More than 40% polygon alpha no-data | 5 / 414 (1.21%) |
| More than 50% polygon alpha no-data | 0 / 414 (0.00%) |
| Maximum polygon alpha no-data | 47.2647% |

The complete-crop no-data mean was 1.3592%. The building-polygon no-data
mean was 1.2548%. Polygon median and 95th percentile were both zero.

The 50%, 75%, and 90% rejection policies remove zero TRAIN buildings and
would produce identical training datasets.

### Materialization validation

The nested 10% materialization contained 69 training samples, 138 validation
samples, zero test samples, zero train/validation overlap, six samples with
`IGNORE=255`, and a maximum resized ignore fraction of 43.7805%.

### Final policy

- use `alpha > 0` as the valid-pixel mask;
- reject the RGB dark-pixel heuristic;
- black-fill RGB pixels where `alpha == 0`;
- assign `IGNORE=255` to invalid target-mask pixels;
- retain every building in the current development corpus;
- reject future crops only when more than 50% of the building polygon is
  alpha-invalid.

Black is a deterministic placeholder, not a missing-data detector.

**Evidence:**

- `docs/preprocessing/uav_missing_data_validation.md`
- `docs/assets/uav-preprocessing/UAV-P01_metric-comparison.png`
- `reports/preprocessing/uav_missing_data/key_findings.csv`
- `reports/preprocessing/uav_missing_data/summary.json`

**Final result:** alpha validity `KEEP`; dark-pixel heuristic `REJECT`;
current samples rejected: `0`.

## UAV-P02 — Global auto-contrast

**Hypothesis:** contrast expansion may reveal subtle damage.

**Finding:** no useful visual or model improvement.

**Image:** `docs/assets/uav-preprocessing/UAV-P02_visual-comparison.png`.

**Decision:** `REJECT`.

**YOLO phase-11 status (2026-08-14):** the seed-17 scientific run is
`NEEDS FULL DATA — INCONCLUSIVE`; no additional seed is authorized. This does
not change the historical CNN decision.

**YOLO evidence:**
`docs/preprocessing/yolov8_uav_phase11_p02_autocontrast.md`.

## UAV-P03 — Median 3×3 denoising

**Hypothesis:** removing impulse noise may make damage features easier to learn.

**Finding:** inconsistent results: improvement on some 10% and 20% comparisons but degradation at 30%. Noise is not the main dataset problem and fine roof/debris information may be lost.

**Image:** `docs/assets/uav-preprocessing/UAV-P03_visual-comparison.png`.

**Decision:** `REJECT`.

**YOLO phase-11 status (2026-08-14):** Miguel approved the
`B00_ISOLATED_96` OpenCV definition. The no-training and real-loader audits
pass on all 3,242 inputs and 40 representative real-loader cases. Every crop
changes; median valid-pixel change is 77.59% and high-frequency energy falls
to 63.74% of B00, or 60.02% in the 757 severe buildings. This is a material
fine-detail risk, not model-benefit evidence. Scientific status remains
`PENDING`. Miguel separately authorized exactly one timing epoch on
2026-08-14. It passed in 67.6739 seconds including validation/checkpoint and
projects 33.83695 minutes for 30 epochs. Its metrics were not extracted or
interpreted. Miguel then separately authorized exactly one 30-epoch seed-17
scientific comparison against B00. It completed with all gates passing and a
registered decision of `NEEDS FULL DATA — INCONCLUSIVE`. Equal-source macro
F1 changes -0.00368 and only two of five sources improve. Pooled macro F1
rises +0.00477, but `major damage` recall falls -0.11594 and dangerous false
negatives rise from 77 to 93. The practical recommendation is to preserve the
historical `REJECT` and exclude median 3x3 from the pipeline. Miguel accepted
that recommendation on 2026-08-14 and closed P03 without further seeds. He
subsequently authorized `Y8-UAV-P04-MASK` preparation. Its corrected v2 static
and real-loader audits pass. Its first authorized timing attempt stopped before
an epoch because P04 was absent from the shared runner allowlist. That
integration and preflight are corrected. On 2026-08-15 Miguel skipped another
timing attempt and authorized exactly one 30-epoch seed-17 scientific run.
Later P04 seeds and
Hurricane Laura access remain unauthorized. The run completed with every gate
passing and `NEEDS FULL DATA — INCONCLUSIVE`: primary classification falls
slightly while severe recall, dangerous false negatives, and segmentation
improve. Miguel closed P04 on 2026-08-15 without later seeds, retained B00 0%,
and excluded masking from the current pipeline.

**YOLO preparation:**
`docs/preprocessing/yolov8_uav_phase11_p03_median3.md`.

# Priority-1 deterministic experiments

## UAV-P04 — Building ROI and context margin

**Status:** `COMPLETE`

**Decision:** `KEEP` the current 0% bounding box. `REJECT` the masked-building
control and +12.5% alternative.

**Source and rationale:** Hasan et al. (2026) use building-centric damage
representations and show that surrounding spatial context can add useful
information. Moderate context may preserve debris, fallen vegetation,
flooding, displaced materials, and nearby damage; excessive context may
distract the classifier and reduce effective building resolution.

The initial two-orthomosaic search compared the masked-building control and
margins 0%, +5%, +10%, +15%, +20%, +25%, +35%, and +50%, then refined around
the TRAIN-30% leader with +12.5% and +17.5%. Its 294 classifier runs found no
stable winner and retained 0% provisionally as `NEEDS FULL DATA`.

Margins were defined as a fraction of bounding-box width/height added to each
corresponding side. Every variant preserved aspect ratio and used symmetric
black padding to square instead of stretching. Alpha-invalid pixels followed
UAV-P01. Global auto-contrast and median denoising were not used.

The focused confirmation added two approved official-Train orthomosaics and
retested only 0%, masked building, and +12.5%. Training used the same fixed 207
historical TRAIN-30% buildings. Evaluation used a deterministic stratified 30%
sample of 331 buildings from `1002-Ft-Myers-Beach-TFD.geo.tif` and
`20210902-LA-DIV-01.geo.tif`. The fixed reference CNN and every training
setting remained unchanged. Five paired seeds produced 15 real runs.

Ian and Ida were evaluated separately and averaged with equal weight. The
expanded manifest passed with zero overlap across sample IDs, building IDs,
orthomosaics, flight/sequence surrogates, exact duplicates, and pHash≤6
perceptual-duplicate groups. No internal-test row, annotation object, pixel,
or final-event data was read.

### Focused confirmation result

| Variant | Equal-event macro F1 ± SD | Paired difference vs 0% (95% CI) | Major recall | Destroyed recall | Decision |
|---|---:|---:|---:|---:|---|
| 0% | 0.3811 ± 0.0363 | Reference | **0.5200** | **0.3734** | `KEEP` |
| +12.5% | **0.3901 ± 0.0280** | +0.0090 [−0.0181, +0.0361] | 0.4838 | 0.3531 | `REJECT` |
| Masked building | 0.3350 ± 0.0109 | −0.0461 [−0.0936, +0.0015] | 0.3657 | 0.1085 | `REJECT` |

+12.5% was the raw mean leader but did not demonstrate improvement over 0%:
the paired confidence interval included zero, it won only three of five seeds,
and the event winner changed from 0% on Ian to +12.5% on Ida. Masking lost to
0% in all five seeds and failed both severe-recall guardrails. Under the
predeclared rule, a statistically indistinguishable added treatment cannot
replace the smaller current crop.

Geometry remained diagnostic only. On evaluation data, 0% used 47.90% of the
model canvas for valid building pixels and 42.22% for visible context;
+12.5% changed those values to 31.41% and 58.67%. Those deterministic changes
did not establish a classification benefit.

**Evidence:**

- `docs/preprocessing/uav_p04_professor_summary.md`
- `docs/assets/uav-preprocessing/UAV-P04_tiebreak_classifier-results.png`
- `docs/assets/uav-preprocessing/UAV-P04_tiebreak_visual-comparison.png`
- `docs/assets/uav-preprocessing/UAV-P04_tiebreak_confusion-matrices.png`
- `reports/preprocessing/uav_p04_tiebreak/summary.json`
- `reports/preprocessing/uav_p04_tiebreak/margin_comparison.csv`
- `reports/preprocessing/uav_p04_tiebreak/run_metrics.csv`
- `reports/preprocessing/uav_p04_tiebreak/uav_p04_tiebreak_manifest.csv`

**Final decision:** `KEEP` 0%. The result selects the simplest defensible
configuration among the tested alternatives after confirmation on two
additional orthomosaics. It is not evidence of a continuous mathematical
optimum, and the untouched final event remains reserved for the eventual
frozen end-to-end pipeline rather than preprocessing selection.

**YOLO phase-11 status (2026-08-14):** the first rejected P04 alternative,
`Y8-UAV-P04-MASK`, passes its corrected v2 static and real-loader gates.
Timing attempt 01 stopped before any epoch or checkpoint due to a missing
shared-runner registration. The integration is corrected and preflight passes,
and Miguel explicitly bypassed another timing attempt on 2026-08-15. The
single authorized 30-epoch seed-17 scientific run is now complete and gives
`NEEDS FULL DATA — INCONCLUSIVE`. Miguel closed P04 with the operational
decision `REJECT`, retained B00 0%, and authorized no later seed. See
`docs/preprocessing/yolov8_uav_phase11_p04_mask.md`.

**YOLO phase-11 status (2026-08-16) — margin +10%:** the second P04 row taken up in
phase 11, `Y8-UAV-P04-M10`, required no new training. An exact-equivalence
audit (13/13 checks, including recomputed materialized-manifest SHA-256 for
both the candidate and the control) confirmed that the existing phase-10 run
`Y8-UAV-M10` reproduces the registry definition under `Y8-UAV-PROTOCOL-v1`
against the same `Y8-UAV-B00` control on the same frozen 3,242-building
population. No dataset was rebuilt, no model was loaded, and no epoch was run.
Applying the frozen phase-11 rule to the three existing paired seeds gives
`NEEDS FULL DATA — INCONCLUSIVE`: the mean equal-source macro F1 delta is
+0.01219 against a frozen boundary of +0.01943, the candidate wins 2 of 3
paired seeds, and dangerous false negatives worsen by +2.67. A seed-17-only
reading would have cleared the boundary at +0.02716 with a +0.0942 major-recall
gain, but Miguel selected the three-seed mean so that two completed seeds are
not discarded after the results are known. The pipeline retains B00 0%. This
YOLO-specific result does not overwrite the small-CNN `KEEP` 0% decision above,
and the phase-10 eligibility for five-seed confirmation is unchanged.
Limitation: unlike a freshly executed phase-11 candidate, these results already
existed and had been read at phase-10 closure, so this row is not blind.

**YOLO phase-11 family closure (2026-08-16):** Miguel concluded UAV-P04. Of the ten
registry rows, `Y8-UAV-P04-MASK` closed as `REJECT` and `Y8-UAV-P04-M10` closed
as `NEEDS FULL DATA — INCONCLUSIVE`. `Y8-UAV-P04-M125` is deferred to the
registered combined margin x resolution experiment and will never be run as a
standalone 96 px repetition; its control there is the resolution-only run at the
same input size, not `Y8-UAV-B00` at 96 px. The remaining seven margins (+5,
+15, +17.5, +20, +25, +35 and +50 percent) are deferred by owner priority. The
basis is that the margin dimension was already swept exhaustively in the
historical small-CNN work above — 294 classifier runs across the same fractions
— with no stable winner, and the YOLO repetition at the most informative point
returned an inconclusive result within the frozen boundary. **Limitation:** it
cannot be claimed that every historical UAV-P04 margin was repeated under YOLO.
The `KEEP` 0% decision above is unchanged and the pipeline retains
`Y8-UAV-B00` at 0%.

## UAV-P05 — Polygon alignment and buffer

**Status:** `COMPLETE`

**Decision:** `REJECT` the added deterministic 10% buffer and the manual
corrected-polygon oracle as pipeline steps. Retain the original 0% bounding
box selected by UAV-P04.

**Protocol correction:** before results, Miguel removed TRAIN-20% and random
translation from UAV-P05. The experiment used only nested TRAIN-10% and the
conditional TRAIN-30% confirmation. Translation robustness remains in
UAV-A03.

**Source and rationale:** official CRASAR alignment JSON files define vectors
from unadjusted pixel coordinates to aligned coordinates. Applying the nearest
vector to each building polygon creates the manually reviewed reference
alignment field. Four small files matching the four existing development
orthomosaics were verified at source revision
`c3f5421e1167bb7e88a765e3afa38bebd9898479`; their combined size was 28,479
bytes. They are development references and are not assumed available for a
new disaster event.

The preregistered geometry audit used all 207 fixed TRAIN-30% buildings. The
mean original-versus-corrected polygon IoU was 0.7752 and the mean center
shift was 32.78 source pixels. The current 0% crop excluded more than 1% of
corrected polygon area for 157 buildings (75.85%) and more than 10% for 19
(9.18%). Effects were material for 30/38 major-damage and 19/20 destroyed
buildings. The gate therefore permitted classifier training.

Among the affected buildings, +5% recovered at least 99% of corrected area
for 110/157 (70.06%); +10% recovered 147/157 (93.63%). The 10% buffer was the
single practical candidate selected before training. Visual evidence used the
same eight deterministic buildings across all variants and remains local
under `outputs/local_context/` as requested.

TRAIN-10% contained the exact nested 69 buildings and every run evaluated the
same fixed 331 buildings from two different orthomosaics. Three paired seeds
(17, 29, 43) used the frozen UAV-P04 CNN and configuration.

| Variant | Geometric role | Equal-event macro F1 | Difference vs original (95% CI) | Seed wins | Major recall | Destroyed recall | Outcome |
|---|---|---:|---:|---:|---:|---:|---|
| Original 0% | Reference | **0.3074** | Reference | — | 0.5429 | **0.4441** | Retain |
| Corrected 0% | Manual oracle | 0.3258 | +0.0184 [−0.1354, +0.1723] | 2/3 | 0.5254 | 0.3934 | `REJECT` |
| Original +10% | Practical candidate | 0.2915 | −0.0159 [−0.1577, +0.1259] | 1/3 | **0.6460** | 0.3173 | `REJECT` |

The practical buffer lost in two seeds, hurt Hurricane Ian, had a confidence
interval crossing zero, and reduced destroyed recall by 12.68 points. The
corrected oracle also had an interval crossing zero, lost one seed, and
reduced destroyed recall by 5.07 points; it was additionally unavailable as a
general inference-time operation. Neither candidate passed the predeclared
TRAIN-10% gate, so no TRAIN-30% classifier runs were performed.

The reused manifest passed with zero overlap in sample, building,
orthomosaic, flight/sequence surrogate, exact-duplicate, and perceptual-
duplicate groups. All 538 corrected polygons passed UAV-P01 alpha eligibility.
No internal-test data, official-Test source, or reserved final event was read.

**Evidence:**

- `docs/preprocessing/uav_p05_polygon_alignment_buffer.md`
- `reports/preprocessing/uav_p05_polygon_alignment/summary.json`
- `reports/preprocessing/uav_p05_polygon_alignment/classifier_summary.json`
- `reports/preprocessing/uav_p05_polygon_alignment/geometry_summary.csv`
- `reports/preprocessing/uav_p05_polygon_alignment/classifier_comparison.csv`
- `reports/preprocessing/uav_p05_polygon_alignment/classifier_paired_differences.csv`
- `reports/preprocessing/uav_p05_polygon_alignment/leakage_audit.json`

**Final result:** alignment error is real, but neither the non-deployable
manual correction nor a deterministic +10% buffer demonstrated a safe,
repeatable classifier benefit. Keep the original 0% crop and continue to
UAV-P06. Automatic alignment and train-only translation robustness require
separate hypotheses and must not be inferred from this rejection.

**YOLO phase-11 status (2026-08-16) — buffer +10%:** the registry row
`Y8-UAV-P05-B10` carries the identical definition and the identical canonical
run as `Y8-UAV-P04-M10`. The exact-equivalence audit recorded under UAV-P04
therefore resolves this row as well, with the same reused paired seeds 17, 29
and 43 and the same phase-11 label `NEEDS FULL DATA — INCONCLUSIVE`. No new
training was performed. The small-CNN `REJECT` decision above is unchanged and
the pipeline retains the original 0% crop.

**YOLO phase-11 family closure (2026-08-16):** UAV-P05 is concluded. Both registry
rows are resolved: `Y8-UAV-P05-B10` by the reuse recorded above, and
`Y8-UAV-P05-ORACLE` as `BLOCKED_UNIFORM_FIVE_SOURCE_COVERAGE` — the manual
alignment files cover only 1,680 of 3,242 buildings across 3 of the 5 sources,
so it can never form a uniform five-source treatment. No row of this family is
runnable. **Limitation:** ORACLE is blocked rather than tested, so full
historical repetition of UAV-P05 under YOLO cannot be claimed.

## UAV-P06 — Input resolution, aspect ratio, padding, interpolation

**Status:** `COMPLETE`

**Decision:** `KEEP` the current 96×96 padded-bilinear input.

**Protocol exception approved by Miguel on 2026-08-01:** use only the fixed
nested TRAIN-30% subset. Do not run TRAIN-10% or TRAIN-20%. This reduces
computation but removes learning-curve evidence across subset sizes. The
comparison compensates with paired seeds, the fixed cross-orthomosaic
evaluation set, per-event reporting, severe-class guardrails, and a staged
screening/confirmation design.

**Hypothesis and problem:** all 207 TRAIN-30% crops lose native pixels at the
current 96×96 input, so subtle roof damage could disappear. Larger inputs may
retain useful evidence, but can also enlarge crops without adding native
detail while substantially increasing computation. The controlled screen
tested whether the added resolution produced a stable benefit.

### Fixed data and model boundary

- training: the exact 207 historical TRAIN-30% buildings used by UAV-P04;
- evaluation: the exact 331 fixed buildings from two different official-Train
  orthomosaics used by UAV-P04/P05;
- events: Ian and Ida reported separately and given equal weight for the
  primary metric;
- leakage: reuse the already validated building, orthomosaic, flight/sequence,
  exact-duplicate, and pHash groups;
- excluded: internal-test rows, official-Test sources, and the reserved final
  event;
- reference classifier: the frozen `SmallDamageCNN`, 25 epochs, batch size 16,
  class-weighted cross-entropy, AdamW, no scheduler, no augmentation, and the
  final epoch;
- normalization: the current `uint8 / 127.5 - 1.0`, pending UAV-P08.

### Geometry and feasibility evidence

The TRAIN-30% geometry audit was completed before model training. It found that
96 downsampled 207/207 buildings, 256 downsampled 197/207, 384 downsampled
150/207, 512 downsampled 73/207, 768 downsampled 13/207, and 1024 downsampled
only 4/207. Conversely, 1024 would upscale 203/207 buildings (98.07%). Because
it adds no native detail for nearly the entire training subset while incurring
the highest cost, 1024 is removed before the feasibility/training stages.
This is an operational/data-content exclusion, not evidence of worse model
accuracy at 1024. Keep 768 as the high-resolution control.

The one-epoch feasibility grid passed at batch size 16 for 96 through 768.
Measured CPU cost increased from 1.53 seconds/epoch and 0.40 GB peak RSS at 96
to 95.36 seconds/epoch and 1.50 GB at 768. Feasibility classification metrics
were not used for selection.

The existing UAV-P04 96×96 runs were reused only after the renderer produced
the same byte-level digest as the historical reference and all model/training
configuration checks passed.

### TRAIN-30% size-screen results

All values below are three-seed means for seeds 17, 29, and 43. The primary
metric is the equal-weight mean of the Ian and Ida macro F1 scores. Confidence
intervals are paired against the 96 baseline.

| Input | Macro F1 | Paired Δ macro F1 [95% CI] | Balanced acc. | Major recall | Destroyed recall | Ordinal MAE | Seconds/epoch |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **96** | **0.4004** | — | **0.4615** | **0.5381** | 0.3268 | **0.6784** | 1.53 |
| 256 | 0.3746 | −0.0258 [−0.1800, +0.1285] | 0.4346 | 0.4429 | 0.2145 | 0.6959 | 7.49 |
| 384 | 0.3710 | −0.0294 [−0.1790, +0.1202] | 0.4162 | 0.3794 | 0.2886 | 0.7628 | 22.30 |
| 512 | 0.3559 | −0.0445 [−0.2041, +0.1150] | 0.4102 | 0.4048 | 0.2466 | 0.7922 | 44.78 |
| 768 | 0.3771 | −0.0233 [−0.1183, +0.0717] | 0.4235 | 0.4111 | **0.3948** | 0.7684 | 95.36 |

| Input | Ian macro F1 | Ida macro F1 | Mean major-recall Δ | Mean destroyed-recall Δ | Promotion |
|---:|---:|---:|---:|---:|---|
| 96 | **0.4032** | 0.3975 | — | — | Baseline |
| 256 | 0.3815 | 0.3678 | −0.0952 | −0.1124 | Fail |
| 384 | 0.3490 | 0.3931 | −0.1587 | −0.0382 | Fail |
| 512 | 0.3280 | 0.3837 | −0.1333 | −0.0803 | Fail |
| 768 | 0.3139 | **0.4402** | −0.1270 | +0.0680 | Fail |

No larger input had a positive mean paired macro-F1 difference. Every larger
input also reduced mean major-damage recall by more than the preregistered
0.05 guardrail. Balanced accuracy was lower and ordinal MAE was worse at every
larger size. Although 768 improved Ida macro F1 and destroyed recall, it hurt
Ian, the primary metric, major-damage recall, balanced accuracy, ordinal MAE,
and computational cost.

Therefore, no size was promoted. The conditional area-interpolation, square-
stretch, and five-seed finalist stages were correctly not run. Their absence
does not establish that those transformations are intrinsically worse; the
preregistered gate made them unnecessary once no larger size was viable.

### Validation and evidence

Independent finalization recalculated 1,035 metric values from all 4,965 raw
per-building predictions. The maximum absolute difference was 3.75×10⁻⁸ with
a 1×10⁻⁷ tolerance. All probability, confusion-matrix, paired-seed,
initialization, data-boundary, and leakage checks passed. No internal-test
row, official-Test source, or reserved final event was read.

- `docs/preprocessing/uav_p06_input_resolution.md`
- `reports/preprocessing/uav_p06_input_resolution/summary.json`
- `reports/preprocessing/uav_p06_input_resolution/final_validation.json`
- `reports/preprocessing/uav_p06_input_resolution/handoff_size_screen.json`
- `reports/preprocessing/uav_p06_input_resolution/audit_summary.json`
- `reports/preprocessing/uav_p06_input_resolution/geometry_summary.csv`
- `reports/preprocessing/uav_p06_input_resolution/baseline_equivalence.json`
- `docs/assets/uav-preprocessing/UAV-P06_metric-comparison.png`
- `docs/assets/uav-preprocessing/UAV-P06_confusion-matrix.png`

The same eight TRAIN-30% examples were inspected across sizes. That source-
imagery comparison remains ignored and local at
`outputs/local_context/uav_p06_input_resolution/UAV-P06_visual-comparison.png`.

**Limitations:** UAV-P06 intentionally has no TRAIN-10%/20% evidence, uses
three paired screen seeds because no finalist qualified, covers four
orthomosaics from two development events, and uses a small scratch CNN as a
preprocessing probe rather than the future final architecture.

**Final result:** retain 96×96, preserve aspect ratio, apply symmetric black
square padding, use bilinear interpolation for RGB, and nearest-neighbor for
alpha or categorical masks. Reject 256, 384, 512, and 768 as replacements
under this fixed reference comparison. No further UAV-P06 training is needed.

### YOLO phase-11 R256 status (2026-08-17)

This newer YOLOv8n-seg result is recorded separately and does not overwrite
the historical small-CNN `KEEP 96×96` decision above. On the frozen full UAV
development set (3,242 buildings; 2,270 TRAIN / 972 VALIDATION; five known
sources), `Y8-UAV-P06-R256` completed paired seeds 17, 29 and 43 with 30 epochs
per seed, zero augmentation, the original polygon, zero context margin and the
same alpha-validity policy.

Against the registered B00-96 control, the three-seed mean equal-source macro
F1 delta is +0.05260, all five sources improve on average and R256 wins 3/3
paired seeds. Mean pooled macro F1 changes +0.03865, combined severe recall
+0.02485, destroyed recall +0.09259, major recall -0.00242, building coverage
+0.01406, Dice +0.01657 and foreground mIoU +0.01852; dangerous false
negatives fall by 5.67 on average. All scientific and leakage checks pass and
Hurricane Laura remains sealed. The formal YOLO decision is `NEEDS FULL DATA
— STRONG IMPROVEMENT ELIGIBLE FOR FIVE-SEED CONFIRMATION`; `KEEP` is not
allowed from three seeds.

Against the active R160 provisional base, the incremental mean equal-source
macro F1 gain is only +0.00600, with 2/3 paired wins and 3/5 sources improving
on average. Mean combined severe recall changes +0.02047 and dangerous false
negatives -4.67, but the safety effect is unstable by seed (-20, +4, +2
dangerous-FN deltas). Building coverage changes -0.00720, minor recall
-0.03114, Dice -0.00789 and foreground mIoU -0.00838. R256 is therefore
eligible for future phase-12 confirmation but is not selected or `KEEP`.

Miguel closed the resolution-only P06 decision on 2026-08-17. The current
YOLO pipeline selects R160 provisionally: its +0.04659 mean equal-source macro
F1 improvement over B00-96 exceeds the frozen +0.01943 boundary, it wins 3/3
paired seeds and all five sources are nonnegative. R256 remains scientifically
promising against B00-96, but its small and mixed incremental benefit does not
justify replacing R160 now. Seeds 59/71 are not authorized. R384/R512/R768
remain blocked by cost; R1024 audit and the area/stretch follow-ups were not
run and are deferred, so full historical P06 repetition under YOLO cannot be
claimed. The separate M10-R160 row remained outside this resolution-only
closure. It completed on 2026-08-20 with a formal `NEEDS FULL DATA —
INCONCLUSIVE` result. Miguel closed it on 2026-08-21 without selecting the
10% margin, retained zero-margin R160, and authorized no additional seeds. It
does not change the already closed resolution-only comparison.

Evidence:

- `docs/preprocessing/yolov8_uav_phase11_p06_r256.md`
- `reports/yolov8_uav/Y8-UAV-P06-R256/three_seed_comparison.json`
- `reports/yolov8_uav/Y8-UAV-P06-R256/seed43/summary.json`
- `reports/yolov8_uav/Y8-UAV-P06-R256/seed43/comparison_to_b00_seed43.json`
- `reports/yolov8_uav/Y8-UAV-P06-R256/seed43/comparison_to_r160_seed43.json`

## UAV-P07 — GSD normalization and scale robustness

**Source and rationale:** Manzini et al. identify input spatial-resolution variation as a major operational challenge. Models may incorrectly associate pixel scale with damage.

Variants:

- direct resize from original crops;
- resample to 3 cm/pixel before model resize;
- resample to 2 cm/pixel before model resize;
- train-time GSD/scale augmentation approximating 2–6 cm/pixel;
- multi-scale training at 384, 512, and 768.

**YOLO phase-11 direct-control closure (2026-08-17):** Miguel authorized
opening P07. Under the one-logical-candidate workflow, this chat resolved only
`Y8-UAV-P07-DIRECT`. The registry already defines that row as the unchanged
`Y8-UAV-B00` control. A fresh equivalence audit reverified the frozen
3,242-building population, the materialized-manifest SHA-256, UAV-P01, zero
augmentation and prohibited preprocessing, the three complete B00 seeds
17/29/43, and zero Hurricane Laura references or reads. The row is therefore
`CLOSED_BY_EXACT_CONTROL_REUSE_NO_NEW_TREATMENT_EFFECT` with zero new epochs.
This is not a `KEEP` decision for direct GSD handling: P07 remains `PENDING`,
and the provisional P06 input resolution remains R160. The next treatment,
`Y8-UAV-P07-GSD03`, requires separate authorization and its exact two-stage
renderer has not been prepared.

**Image:** `docs/assets/uav-preprocessing/UAV-P07_visual-comparison.png`.

| Variant | In-distribution macro F1 | Unseen-event macro F1 | Performance by GSD bin |
|---|---:|---:|---|
| Direct resize | Existing B00 control, seeds 17/29/43 reused | Final event sealed and unread | Existing direct source GSDs: 3.08–12.70 cm/pixel |
| 3 cm/pixel | — | — | — |
| 2 cm/pixel | — | — | — |
| GSD augmentation | — | — | — |
| Multi-scale | — | — | — |

**Decision at the 2026-09-01 freeze:** reject the tested GSD03-R160
implementation and retain direct R160. GSD02, GSD augmentation and multiscale
rows are operationally scope-closed, not claimed empirically inferior. A new
fixed-footprint physical-scale design would be a new methodology proposal.

**YOLO evidence:**
`docs/preprocessing/yolov8_uav_phase11_p07_direct.md`.

## UAV-P08 — RGB normalization matched to pretraining

**Source and rationale:** Corley et al. (2024) show that matching input size and normalization to pretraining can substantially improve remote-sensing transfer learning. LADI v2 uses model-specific preprocessing for low-altitude disaster imagery.

Variants:

- RGB divided by 255 only;
- ImageNet mean/std;
- UAV training-set mean/std;
- exact processor distributed with the selected pretrained backbone.

**YOLO phase-11 RGB/255 control closure (2026-08-17):** Miguel authorized
opening P08. Under the one-logical-candidate workflow, this chat resolved only
`Y8-UAV-P08-RGB255`. The registry defines that row as the unchanged
`Y8-UAV-B00` control. A fresh equivalence audit reverified the frozen
3,242-building population, materialized-manifest SHA-256, UAV-P01, zero
augmentation and prohibited preprocessing, the three complete B00 seeds
17/29/43, and zero Hurricane Laura references or reads. It also reverified the
pinned Ultralytics 8.4.104 source hash and the exact input operation
`batch["img"] = batch["img"].float() / 255`, without ImageNet mean/std.

The row is therefore
`CLOSED_BY_EXACT_CONTROL_REUSE_NO_NEW_TREATMENT_EFFECT` with zero new epochs.
At the time, this was not a `KEEP` decision for RGB/255 and P08 remained
`PENDING`. The 2026-09-01 owner freeze later retained native RGB/255 and closed
the alternative normalization rows without claiming that they were
empirically inferior. Any future ImageNet/UAV standardization test must make
the treatment of black padding and alpha-invalid black fill explicit because
mean/std standardization changes numeric zero into a nonzero value.

**Image:** `docs/assets/uav-preprocessing/UAV-P08_visual-comparison.png` or a channel-distribution plot.

| Variant | Macro F1 | Convergence speed | Calibration |
|---|---:|---:|---:|
| [0,1] only | — | — | — |
| ImageNet | — | — | — |
| UAV statistics | — | — | — |
| Backbone processor | — | — | — |

**Decision at the 2026-09-01 freeze:** retain the native pretrained RGB/255
processor. Alternative standardization is an operational scope closure, not a
formal experimental `REJECT`.

**YOLO evidence:**
`docs/preprocessing/yolov8_uav_phase11_p08_rgb255.md`.

## UAV-P09 — Exterior treatment for masked buildings

**Hypothesis:** black mask exteriors may create artificial edges or remove useful context.

Variants:

- black;
- training-set mean RGB;
- blurred context;
- attenuated context;
- unchanged context.

**Image:** `docs/assets/uav-preprocessing/UAV-P09_visual-comparison.png`.

| Variant | Macro F1 | Minority-class F1 | Mask-edge shortcut evidence |
|---|---:|---:|---|
| Black | — | — | — |
| Mean RGB | — | — | — |
| Blurred context | — | — | — |
| Attenuated context | Seed-17 pooled macro F1 0.62743; formal result inconclusive; operational `REJECT` | Major precision +0.03876 but recall -0.09420 and F1 -0.03737; destroyed precision +0.00702, recall +0.08889 and F1 +0.04380; dangerous FN +5 vs B00 | Exact-label v2; building RGB unchanged; segmentation improves; closed without later seeds |
| Unchanged context | — | — | — |

**Decision at the 2026-09-01 freeze:** retain unchanged tight-crop context.
Black masking and attenuation remain excluded by their recorded evidence;
mean-fill and blur-only rows are scope-closed without an empirical `REJECT`.

### YOLO phase-11 attenuated preparation (2026-08-17)

Miguel authorized preparation and audit of only
`Y8-UAV-P09-ATTENUATED`; no timing or scientific epoch was authorized. The
frozen treatment multiplies alpha-valid exterior RGB by 0.50 on B00-96 while
leaving building pixels bit-exact and invalid pixels black, identically in
TRAIN and VALIDATION.

A candidate-specific v2 was required. The legacy shared P09 loader path used
Ultralytics' 1,000-point float32 resampling instead of the exact frozen YOLO
label. It disagreed with the intended boundary in 20/20 audited TRAIN cases
(2,537 pixels) and 19/20 VALIDATION cases (2,395 pixels). V2 reads the
hash-frozen label directly and has zero mismatches against the direct
exact-label transform.

The complete no-training audit passes for all 3,242 buildings. The treatment
changes 3,173 crops, including 741/757 severe-class crops. Median valid
exterior occupies 25.19% of the canvas and its median luminance ratio is
0.50000. Building RGB maximum absolute difference is zero, invalid RGB remains
black, all leakage and determinism checks pass, and the real YOLO loader
preserves targets bit-exact to B00 on 20 TRAIN and 20 VALIDATION cases. No
model, epoch, candidate metric, Laura access, download, or external execution
occurred.

The candidate remains `PENDING`; this evidence establishes a safe isolated
implementation, not a performance improvement. P07 and P08 remain pending,
and P09 mean/blur were not advanced.

Miguel then separately authorized exactly one temporary timing epoch, seed 17,
over the frozen 2,270 TRAIN / 972 VALIDATION population. It completed in
103.723 seconds including validation and checkpoint, with 148.463 seconds
total wall time. The linear 30-epoch projection is 51.8615 minutes,
`WITHIN_TARGET`. Model metrics were not extracted, interpreted, compared, or
used; there were zero scientific epochs, other seeds, other candidates, Laura
references, or Laura reads. The one-use authorization is consumed. The next
gate is separate authorization for one 30-epoch scientific seed-17 run. Full
evidence is in
`docs/preprocessing/yolov8_uav_phase11_p09_attenuated.md`.

Miguel granted that separate authorization on 2026-08-17: exactly one
30-epoch run with seed 17, 2,270 TRAIN / 972 VALIDATION and B00 as control.
Scientific metrics may be calculated and evaluated. The fail-closed preflight
passes with 3,242 inputs, model not loaded, zero epochs, exact P09 v2, and
Laura 0/0. No other seed, repeat or candidate is authorized. One seed cannot
produce `KEEP`.

The authorized scientific run completed all 30 epochs and evaluated all 30
checkpoints across the 19 registered thresholds (570 pairs). Epoch 23 and
confidence 0.65 were selected. Against B00 seed 17, equal-source macro F1
changes +0.01259, inside the frozen +/-0.01943 variability boundary, and
pooled macro F1 changes only +0.00108. Three of five sources are nonnegative.
Major-damage recall falls -0.09420, combined severe recall falls -0.02193, and
dangerous false negatives increase from 77 to 82, although destroyed recall
rises +0.08889. Dice, foreground mean IoU, and ignore-aware mask mAP50-95 rise
+0.03640, +0.05990, and +0.16869 respectively.

The formal result is `NEEDS FULL DATA — INCONCLUSIVE`: the primary improvement
is not outside normal seed variability, the major-recall safety guardrail
fails, and one seed cannot produce `KEEP`. The practical recommendation is to
retain B00 and close attenuated context as an operational `REJECT`, without
spending more seeds, because the segmentation signal does not compensate for
the major-damage classification loss.

Before closure, precision was reviewed together with recall and F1. For
`major damage`, precision rises from 0.48551 to 0.52427 (+0.03876), but recall
falls from 0.48551 to 0.39130 (-0.09420) and F1 falls from 0.48551 to 0.44813
(-0.03737). For `destroyed`, precision rises from 0.72632 to 0.73333, recall
from 0.76667 to 0.85556, and F1 from 0.74595 to 0.78974. The major-damage
precision improvement therefore does not remove the safety concern: the model
makes somewhat more reliable major predictions but misses substantially more
real major-damage buildings.

Miguel explicitly closed `Y8-UAV-P09-ATTENUATED` on 2026-08-18. The formal
scientific label remains `NEEDS FULL DATA — INCONCLUSIVE`; the operational
pipeline decision is `REJECT`; B00 is retained; and no later attenuation seed
is authorized. At the time this closed only the attenuated row. The later
`Y8-UAV-PREPROCESSING-FREEZE-v1` owner decision closed the remaining P09 scope
and retained unchanged context without relabelling the unrun rows as formal
experimental rejects.

The first final-reporting attempt failed after all training and evaluation had
finished because a reporting helper omitted its return value. The preserved
failure record is
`reports/yolov8_uav/Y8-UAV-P09-ATTENUATED/scientific_attempt_01_failure.json`.
The final comparison was recovered from existing artifacts after verifying
all checkpoints, evaluations, hashes, and gates. Recovery loaded no model,
ran zero epochs, and repeated no checkpoint inference. Laura remained at zero
references and zero source reads. No rerun or additional authorization was
used.

# Train-only augmentation experiments

## UAV-A01 — Flips and rotations

**Status:** `COMPLETE`

**Decision:** `REJECT` flips and rotations. Retain no geometric augmentation.

**Protocol exception approved by Miguel on 2026-08-02:** use only the fixed
TRAIN-30% subset (207 buildings) and do not run TRAIN-10% or TRAIN-20%. This
reduces computation but removes learning-curve evidence across subset sizes.
Compensate with the fixed cross-orthomosaic evaluation set (331 buildings),
paired initialization, a three-seed screen, five-seed confirmation for at most
one finalist, per-event reporting, severe-class guardrails, and a staged stop
rule. Reuse historical no-augmentation runs only after byte-level input and
configuration equivalence pass.

**Source and rationale:** Fan (2026) supports augmentation in high-resolution UAV classification. Overhead building damage should normally be invariant to cardinal orientation. Exact right-angle rotations preserve detail better than large interpolated rotations.

Continuous rotations are conditional. Before classifier training, a geometric
audit must confirm that the in-place transform retains at least 99% of the
building-mask pixels for at least 95% of fixed TRAIN-30% buildings at the
preregistered audit angles. A continuous candidate that fails this gate is
rejected operationally without classifier training because it would test
target clipping or artificial fill together with rotation.

The orientation audit found no strong global concentration: the dominant
15-degree bin contained 37/207 TRAIN-30% buildings (17.87%), and normalized
orientation entropy was 0.9186. The destroyed class was less diverse, but it
contained only 20 buildings and did not justify an unproven transform.

Continuous rotations failed the predeclared geometric gate. At ±15 degrees,
only 149/207 buildings (71.98%) retained at least 99% of their mask area across
the audit angles; the minimum was 93.21%. At ±40 degrees, only 134/207
(64.73%) passed and the minimum was 86.57%. The destroyed-class pass rate at
±40 degrees was 50%. Both were rejected before classifier training because
they added black corners and clipped target evidence.

The exact-transform screen used the fixed 207 TRAIN-30% buildings, the fixed
331-building evaluation set from two different orthomosaics, and paired seeds
17, 29, and 43. Historical no-augmentation runs were reused only after
byte-level rendering and configuration equivalence passed.

| Variant | Equal-event macro F1 | Paired difference [95% CI] | Balanced acc. | Major recall | Destroyed recall | Ordinal MAE | Seed wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| **None** | **0.4004** | Reference | **0.4615** | **0.5381** | 0.3268 | **0.6784** | — |
| Horizontal flip | 0.3827 | −0.0176 [−0.1455, +0.1102] | 0.4505 | 0.4841 | 0.2579 | 0.6875 | 1/3 |
| Horizontal + vertical flips | 0.3870 | −0.0134 [−0.0872, +0.0604] | 0.4465 | 0.4540 | 0.3041 | 0.6992 | 2/3 |
| Flips + right-angle rotations | 0.3850 | −0.0154 [−0.1918, +0.1611] | 0.4468 | 0.3206 | **0.3873** | 0.7082 | 1/3 |
| Continuous ±15° | Not trained | Failed geometry gate | — | — | — | — | — |
| Continuous ±40° | Not trained | Failed geometry gate | — | — | — | — | — |

No exact augmentation had a positive mean primary-metric difference. None
beat no augmentation in either event mean. Horizontal flip and H/V flips
reduced major recall by 5.40 and 8.41 points; the eight-symmetry variant
reduced it by 21.75 points and lost on that recall in all three paired seeds.
No candidate reached the screen gate, so seeds 59 and 71 were correctly not
run.

Independent finalization recalculated 264 metrics from all 3,972 raw
per-building predictions. The maximum absolute difference was 2.19×10⁻⁸ with
a 1×10⁻⁷ tolerance. Probability, confusion-matrix, initialization, data-
boundary, and leakage checks passed. No internal-test row, official-Test
source, or reserved final event was read.

**Evidence:**

- `docs/preprocessing/uav_a01_geometric_augmentation.md`
- `reports/preprocessing/uav_a01_geometric_augmentation/summary.json`
- `reports/preprocessing/uav_a01_geometric_augmentation/final_validation.json`
- `reports/preprocessing/uav_a01_geometric_augmentation/orientation_audit.csv`
- `reports/preprocessing/uav_a01_geometric_augmentation/continuous_rotation_geometry_audit.csv`
- `reports/preprocessing/uav_a01_geometric_augmentation/screen_variant_comparison.csv`
- `reports/preprocessing/uav_a01_geometric_augmentation/screen_paired_differences.csv`
- `docs/assets/uav-preprocessing/UAV-A01_metric-comparison.png`
- `docs/assets/uav-preprocessing/UAV-A01_confusion-matrix.png`

The raw-versus-transformed source-image figure remains local and ignored at
`outputs/local_context/uav_a01_geometric_augmentation/UAV-A01_visual-comparison.png`.

**Final result:** `REJECT` all tested UAV-A01 augmentations and keep the
training pipeline unchanged. This result is limited to TRAIN-30%, four
development orthomosaics, and the frozen scratch CNN; reopening it would
require a new hypothesis and, for continuous angles, a rotation-safe crop that
does not confound orientation with lost building evidence.

### Advisor-requested YOLO/R160 reopening — 2026-08-21

Miguel authorized no-training preparation of exactly two geometric logical
rows: `Y8-UAV-A01-FLIPS-HV-R160` and `Y8-UAV-A01-ROT3-R160`. This does not
erase or rewrite the historical `REJECT` result above.

- Flips use independent exact horizontal and vertical reflections, each with
  probability 0.5. They do not interpolate or clip the target.
- The small rotation is applied with probability 0.5 and samples one angle
  uniformly from −3° to +3°. The complete source canvas is fitted inside the
  160 px output, preserving at least 95% linear scale.
- All 2,270 TRAIN buildings passed the geometry gate: zero clipped polygons
  for H/V flips or the −3°/+3° extremes, including zero clipped `major damage`
  or `destroyed` polygons.
- The real YOLO loader keeps RGB, alpha validity, boxes, and masks aligned;
  VALIDATION is bit-exact to the R160 control.

The same 20 TRAIN examples were reviewed technically with no unexplained
artifact; Miguel approved the sheet on 2026-08-21. No model, timing epoch,
scientific epoch, or candidate metric was used during preparation. The
rotation row remains `PENDING`; the flips row later completed seed 17 as
described below. The pipeline continues to use no geometric augmentation.

On 2026-08-22 Miguel separately authorized exactly one temporary timing epoch
for `Y8-UAV-A01-FLIPS-HV-R160`: CPU, R160, batch 16, seed 17, and the unchanged
2,270 TRAIN / 972 VALIDATION roles. It completed in 98.878 seconds including
validation and checkpoint, with 115.830 seconds total wall time and a linear
30-epoch projection of 49.439 minutes (`WITHIN_TARGET`). The runner extracted
or interpreted no model-quality metric. Exactly one timing epoch and one epoch
checkpoint completed; zero scientific epochs, other seeds, other candidates,
or Laura reads occurred. This timing result is not scientific evidence and
does not change `PENDING` or the retained no-augmentation pipeline. Its
one-shot authorization is consumed; a 30-epoch seed-17 run requires separate
authorization.

Miguel then requested the terminal command for the complete experiment. This
separately authorizes exactly one scientific seed-17 run: 30 CPU epochs at
R160 with batch 16, flips only on TRAIN, clean VALIDATION, all 30 checkpoints,
and all 570 registered checkpoint-threshold evaluations against the frozen
R160 seed-17 control. The full 3,242-input preflight passes with zero model
loads and zero scientific epochs. Metrics from this scientific run may be
viewed. One seed cannot produce `KEEP`; retry, later seed, rotation, Gaussian
noise, another candidate, split changes, and Laura access remain unauthorized.

The authorized seed-17 run then completed all 30 epochs, 30 checkpoints, and
570 evaluations. The registered rule selected epoch 28 and confidence 0.60.
Against the paired R160 control, equal-source macro F1 changed +0.00349, inside
the frozen ±0.01943 variability band; four of five sources improved, but Ft
Myers Beach changed -0.08568. Pooled macro F1, weighted F1, and balanced
accuracy improved +0.02982, +0.02200, and +0.02627. F1 improved for every
class; major recall rose +0.10870, destroyed recall rose +0.01111, and
dangerous false negatives fell from 88 to 73. Counterevidence is mixed
segmentation and detection: mask mAP50-95 rose +0.02956, while coverage fell
-0.01646, Dice fell -0.01444, foreground mean IoU fell -0.01279, and missed
buildings rose from 27 to 43. All checks passed and Laura remained 0/0.

The formal result is `NEEDS FULL DATA — INCONCLUSIVE`; the historical UAV-A01
`REJECT` remains unchanged, the new flips row is not in the pipeline, and one
seed cannot produce `KEEP`. Paired seeds 29/43 are scientifically justified
only as an optional follow-up to test stability; they, rotation, Gaussian
noise, another candidate, retry, and final-event access remain unauthorized
until Miguel decides separately.

Miguel then authorized exactly the next paired seed, 29, and requested its
terminal command. The treatment, frozen split, 30-epoch schedule, 30-checkpoint
evaluation, 19 thresholds, and decision rule remain unchanged; only the
registered deterministic training/augmentation seed and the paired R160
control move from 17 to 29. The fail-closed preflight passed all 3,242 inputs
with zero model loads and zero epochs. Seed-17 evidence and the R160 seed-29
control matched their expected hashes. Seed 43, retry, rotation, Gaussian
noise, another candidate, split changes, external access, and Laura remain
unauthorized. The seed-29 manual run has not started.

The seed-29 run subsequently completed 30 epochs, 30 checkpoints, and all 570
evaluations. It selected epoch 24 and confidence 0.45. Against paired R160 seed
29, equal-source macro F1 changed +0.04243, pooled macro F1 +0.00485, weighted
F1 +0.00706, balanced accuracy +0.03293, major recall +0.05072, destroyed
recall +0.02222, and dangerous false negatives 74 → 64. Coverage, Dice,
foreground mean IoU, and mask mAP50-95 also improved. The isolated seed label
is `NEEDS FULL DATA — STRONG IMPROVEMENT`.

Counterevidence remains material: only 3/5 sources improved, the Ida source
changed -0.04580, the +0.21894 Idalia result dominates the source-balanced
gain, and destroyed precision/F1 fell -0.08373/-0.03757 despite higher recall.
Across seeds 17/29, both paired seeds win and mean equal-source macro F1 delta
is +0.02296, with major recall +0.07971 and dangerous false negatives -12.5
on average. Mean source signs are nonnegative for 3/5 sources; destroyed
precision/F1 remain -0.03217/-0.01110 on average.

The formal interim decision remains `NEEDS FULL DATA — INCONCLUSIVE` because
only two of the planned 17/29/43 screen seeds are complete. `KEEP` and a
pipeline change remain prohibited. Seed 43 is the scientifically justified
next step, but it requires a separate authorization; retry, rotation, Gaussian
noise, another candidate, split changes, external access, and Laura remain
unauthorized.

Evidence:

- `docs/preprocessing/yolov8_uav_advisor_augmentations.md`
- `reports/yolov8_uav/Y8-UAV-ADVISOR-AUGMENTATIONS-v1/no_training_audit.json`
- `reports/yolov8_uav/Y8-UAV-ADVISOR-AUGMENTATIONS-v1/loader_integration_audit.json`
- `reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/summary.json`
- `reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/comparison_to_r160_seed17.json`
- `configs/yolov8_uav_advisor_flips_seed29_scientific.json`
- `reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/seed29/summary.json`
- `reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/seed29/comparison_to_r160_seed29.json`
- `reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/two_seed_interim_comparison.json`

Seed 43 subsequently completed the registered three-seed screen. The flips
candidate won 3/3 paired seeds and improved mean equal-source macro F1 by
+0.02278, with 4/5 sources nonnegative, major/destroyed recall changes of
+0.05556/+0.01852, and 10.0 fewer dangerous false negatives on average. The
counterevidence is source concentration in Idalia and mean coverage, Dice,
and foreground mean-IoU changes of -0.02126/-0.02020/-0.01934. The formal
decision is `NEEDS FULL DATA — STRONG IMPROVEMENT ELIGIBLE FOR FIVE-SEED
CONFIRMATION`, not `KEEP`. Miguel chose on 2026-08-23 to defer that optional
confirmation and move to the already frozen small-rotation candidate. Flips
remain outside the pipeline and are not rewritten as `REJECT`.

On 2026-08-30 Miguel authorized preparation, but no training, of the final
five-seed confirmation. The exact future design adds seeds 59 and 71 to both
R160 and flips. Because R160 itself must be compared with B00 at the same
seed, the complete preparation contains six future runs: B00, R160, and
R160+flips at seed 59, followed by the same three conditions at seed 71. The
zero-model preflight passes all six configurations over the unchanged 3,242
cases; it started zero epochs, computed zero candidate metrics, found empty
future output locations, and kept Laura at 0 references / 0 source reads.
Execution remains separately gated run by run. The confirmation rule and paired 95% Student-t
interval are fixed before either new seed; leave-one-seed-out and
leave-one-source-out positivity operationalize the existing requirement that
the result not be driven by one seed or source.

Miguel subsequently authorized exactly one metric-blind R160 timing epoch
with seed 59 for cost estimation only. It completed in 95.854 seconds including
validation and checkpoint writing, with 127.493 seconds total wall time, and
projects 47.927 training minutes for one 30-epoch R160 run. Combining the
fresh R160 projection with the registered historical B00 and flips means gives
304.43 training-only minutes for the six-run confirmation block; complete
checkpoint evaluation is additional. The trainer's automatically printed
quality metrics were not extracted, interpreted, or used. The temporary
checkpoint is isolated from scientific outputs, Laura remained 0/0, and the
one-shot authorization is consumed. Scientific execution, retry, B00, flips,
seed 71, split changes, and final-event access remain unauthorized.

`Y8-UAV-A01-ROT3-R160` was the next active candidate in the historical
sequence. Its definition remained probability 0.5, one uniform angle from -3
to +3 degrees when applied, TRAIN only, with the complete R160 source canvas
fitted inside the output and clean VALIDATION. All 2,270 TRAIN polygons passed
with zero clipping, including severe classes; minimum linear scale was
0.951506; visual review and real-loader alignment passed; VALIDATION was
bit-exact to R160. Its seeds 17/29/43 later completed with the formal decision
`NEEDS FULL DATA — INCONCLUSIVE`. Miguel closed ROT3 without later seeds or
pipeline effect before proceeding to Gaussian. The current work is the
seed-59/71 R160/flips confirmation described above. B00/R160/flips seed 59 and
B00/R160 seed 71 are complete. The frozen five-seed R160-vs-B00 rule gives
`KEEP`, within the known-source claim boundary, and awaits Miguel's pipeline
review. Flips seed 71 remains separately blocked.

Additional evidence:

- `reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/seed43/summary.json`
- `reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/seed43/comparison_to_r160_seed43.json`
- `reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/three_seed_comparison.json`
- `configs/yolov8_uav_advisor_rot3_timing.json`
- `scripts/run_yolov8_uav_advisor_rot3_timing.py`
- `configs/yolov8_uav_r160_flips_five_seed_confirmation.json`
- `docs/preprocessing/yolov8_uav_r160_flips_five_seed_confirmation.md`
- `configs/yolov8_uav_r160_confirmation_timing.json`
- `reports/yolov8_uav/Y8-UAV-R160/timing_seed59_epoch.json`

## UAV-A02 — Brightness, contrast, gamma, saturation

**Status:** `COMPLETE`

**Decision:** `REJECT` brightness, contrast, gamma, and saturation augmentation.
Retain no photometric augmentation.

**Protocol exception approved by Miguel on 2026-08-02:** use only the fixed
TRAIN-30% subset (207 buildings); do not run TRAIN-10% or TRAIN-20%. The
experiment reused the fixed 331-building cross-orthomosaic evaluation set,
paired seeds 17/29/43, and seeds 59/71 for one conditional finalist.

**Dataset-specific rationale:** the TRAIN audit found mean luminance 0.5301
for Ian versus 0.5798 for Ida, luminance standard deviation 0.2386 versus
0.1902, and mean saturation 0.0432 versus 0.0924. This justified testing mild
flight-illumination robustness, but each event had one TRAIN orthomosaic, so
event and source effects cannot be separated.

The cumulative variants were none, brightness ±10%, brightness and contrast
±10%, the previous transforms plus gamma 0.9–1.1, and the previous transforms
plus saturation ±10%. Parameter draws were reproducible and shared across
nested variants. Augmentation was applied only to TRAIN. Alpha-invalid pixels
and padding were excluded from contrast statistics and restored to black.
Evaluation remained unchanged.

### Three-seed screen

| Variant | Macro F1 | Paired Δ [95% CI] | Balanced acc. | Major recall | Destroyed recall | Seed wins |
|---|---:|---:|---:|---:|---:|---:|
| None | 0.4004 | Reference | 0.4615 | 0.5381 | **0.3268** | — |
| Brightness | 0.4012 | +0.0008 [−0.0938, +0.0955] | **0.4847** | **0.6413** | 0.3151 | 2/3 |
| Brightness + contrast | **0.4031** | +0.0027 [−0.0754, +0.0808] | 0.4778 | 0.6079 | 0.2989 | 2/3 |
| + gamma | 0.3900 | −0.0104 [−0.0896, +0.0688] | 0.4655 | 0.6032 | 0.3454 | 1/3 |
| + saturation | 0.4027 | +0.0023 [−0.0792, +0.0838] | 0.4762 | 0.6048 | 0.3072 | 1/3 |

Brightness plus contrast was the preregistered screen leader and received the
two extension seeds.

### Five-seed confirmation

| Metric | None | Brightness + contrast | Paired Δ [95% CI] |
|---|---:|---:|---:|
| Equal-event macro F1 | 0.3811 | **0.4083** | +0.0272 [−0.0333, +0.0876] |
| Weighted F1 | 0.4199 | **0.4552** | +0.0353 [−0.0546, +0.1252] |
| Balanced accuracy | 0.4455 | **0.4765** | +0.0310 [−0.0155, +0.0775] |
| Major recall | 0.5200 | **0.6152** | +0.0952 [−0.0442, +0.2346] |
| Destroyed recall | **0.3734** | 0.2846 | −0.0887 [−0.2668, +0.0893] |

The candidate improved mean macro F1 in both event aggregates and in four of
five paired seeds, but the paired confidence interval included zero and
destroyed recall dropped by 8.87 points, beyond the preregistered five-point
guardrail. Independent validation recalculated 418 metrics from 6,289 raw
predictions and passed every probability, initialization, data-boundary,
leakage, evaluation, and invalid-pixel check.

**Evidence:**

- `docs/preprocessing/uav_a02_photometric_augmentation.md`
- `reports/preprocessing/uav_a02_photometric_augmentation/summary.json`
- `reports/preprocessing/uav_a02_photometric_augmentation/final_validation.json`
- `reports/preprocessing/uav_a02_photometric_augmentation/illumination_summary.csv`
- `reports/preprocessing/uav_a02_photometric_augmentation/screen_variant_comparison.csv`
- `reports/preprocessing/uav_a02_photometric_augmentation/final_variant_comparison.csv`
- `docs/assets/uav-preprocessing/UAV-A02_metric-comparison.png`
- `docs/assets/uav-preprocessing/UAV-A02_confusion-matrix.png`

The source-image comparison remains local and ignored at
`outputs/local_context/uav_a02_photometric_augmentation/UAV-A02_visual-comparison.png`.

**Final result:** the observed illumination variation justified the test, but
the registered mild cumulative augmentation did not prove a stable benefit
that was safe for the destroyed class. Keep the training pipeline unchanged.

## UAV-A03 — Translation and crop jitter

**Status:** `COMPLETE`

**Decision at UAV-A03 completion:** `REJECT` translation augmentation. Retain
none. The 90% and 80% scale-changing crop variants were deferred to UAV-A04.

**Protocol approved by Miguel on 2026-08-03:** use only the fixed TRAIN-30%
subset. Do not repeat TRAIN-10% or TRAIN-20%. Audit all registered translation
intensities before classifier training, stop any geometrically unsafe
intensity, and confirm at most one screen leader with two additional seeds.

**Dataset-specific hypothesis:** UAV-P05 established that released and
manually aligned polygons have a mean center displacement of 32.78 source
pixels, equal to 5.75% of the original bounding-box diagonal on average and
10.60% at the 95th percentile. The current 0% crop excluded more than 1% of
the corrected building area for 157/207 TRAIN-30% buildings. Train-only
translation of the crop window may make the classifier less sensitive to
small localization error, but excessive translation may remove label-bearing
roof or debris evidence.

**Fixed boundary:** use the same 207 TRAIN-30% buildings, 331-building
cross-orthomosaic development evaluation set, leakage groups, model,
optimization, 96x96 input, original polygon, 0% crop, alpha handling, and
normalization as UAV-P06/A01/A02. Evaluation remains unaugmented for the
primary comparison. No internal-test row, official-Test source, or reserved
final event may be read.

**Translation definition:** keep the original source-window width and height,
move its center by an independently sampled horizontal and vertical amount,
read real neighboring source pixels, then apply the frozen 96x96
aspect-preserving padded-bilinear renderer. Draws are deterministic from seed,
epoch, and sample ID and are shared across intensities before scaling. Alpha-
invalid or out-of-bounds source pixels remain black under UAV-P01.

Variants:

- none;
- ±2% translation;
- ±5% translation;
- ±10% translation;
- random crop retaining at least 90% of the ROI — deferred to UAV-A04 because
  cropping followed by resize changes both position and scale;
- random crop retaining at least 80% of the ROI — deferred to UAV-A04 for the
  same reason.

The deferred crop variants are not performance-based rejections. Training
them here would confound translation with zoom and duplicate the registered
UAV-A04 question.

**Subsequent status:** UAV-A04 completed and rejected centered zoom. It did
not add an independent random crop-position shift, because that would
reintroduce the UAV-A03 translation component without a new dataset-specific
hypothesis. The current pipeline retains neither translation nor centered
zoom/crop augmentation.

**Pretraining geometric gate:** evaluate the eight maximum cardinal/corner
directions for every translation intensity on all 207 TRAIN-30% polygons. A
candidate may train only when at least 95% of buildings retain at least 90%
of their released polygon in the worst audited direction, at least 90% of
both `major damage` and `destroyed` buildings meet that threshold, and no
building retains less than 80%. Report the complete retention distribution,
alpha-invalid change, event/class effects, and the same representative visual
samples for every intensity.

**Classifier screen:** paired seeds 17, 29, and 43. A candidate can become the
single finalist only with a positive mean paired equal-event macro-F1
difference, at least two seed wins, no mean `major damage` or `destroyed`
recall drop greater than 0.05, and a passed geometric gate. Seeds 59 and 71
are conditional on that screen.

**Final KEEP rule:** require a positive paired 95% confidence interval, wins
in both development events and all five seeds, no severe-class recall
guardrail violation, and improved performance under a common deterministic
synthetic-offset stress test. Because historical baseline artifacts do not
contain model weights, baseline retraining for that stress comparison is
allowed only after a finalist exists. It is skipped otherwise.

### Geometry gate

| Variant | Buildings retaining ≥90% | Major pass | Destroyed pass | Mean worst retention | Minimum | Outcome |
|---|---:|---:|---:|---:|---:|---|
| ±2% | 207/207 | 38/38 | 20/20 | 99.41% | 96.10% | Train |
| ±5% | 206/207 | 37/38 | 20/20 | 97.21% | 89.43% | Train |
| ±10% | 151/207 | 28/38 | 11/20 | 91.34% | 79.08% | `REJECT BEFORE TRAINING` |

±10% failed every preregistered retention guardrail and was not trained.
Alpha-invalid and padding pixels remained black throughout the audit.

### Three-seed screen

| Variant | Equal-event macro F1 | Paired difference [95% CI] | Seed wins | Balanced acc. | Major recall | Destroyed recall | Outcome |
|---|---:|---:|---:|---:|---:|---:|---|
| None | 0.4004 ± 0.0325 | Reference | — | 0.4615 | 0.5381 | **0.3268** | Retain |
| ±2% | 0.4015 ± 0.0067 | +0.0011 [−0.0726, +0.0748] | 1/3 | 0.4661 | 0.6063 | 0.3292 | `REJECT` |
| ±5% | **0.4076 ± 0.0217** | +0.0073 [−0.0198, +0.0343] | 2/3 | **0.4816** | **0.6333** | 0.2917 | `REJECT` after staged stop |

±2% failed the screen because it won only one seed. ±5% was the provisional
screen leader, but it had already lost seed 29. The final rule required a win
in all five paired seeds, so seeds 59 and 71 could not make `KEEP` reachable.
The extension and conditional stress-baseline reruns were stopped as non-
decisive. ±5% also improved Ian but reduced Ida and lowered destroyed recall
by 3.52 points.

Independent validation recalculated 198 metrics from 2,979 raw predictions
across nine payloads. The maximum absolute difference was 2.19×10⁻⁸ at a
1×10⁻⁷ tolerance. Initialization, probability, metric, alpha, leakage, and
data-boundary checks passed. No internal-test row, official-Test source, or
reserved final event was read.

**Evidence:**

- `docs/preprocessing/uav_a03_translation_augmentation.md`
- `reports/preprocessing/uav_a03_translation_augmentation/summary.json`
- `reports/preprocessing/uav_a03_translation_augmentation/final_validation.json`
- `reports/preprocessing/uav_a03_translation_augmentation/geometry_group_summary.csv`
- `reports/preprocessing/uav_a03_translation_augmentation/screen_variant_comparison.csv`
- `docs/assets/uav-preprocessing/UAV-A03_metric-comparison.png`
- `docs/assets/uav-preprocessing/UAV-A03_confusion-matrix.png`

The source-image comparison remains local and ignored at
`outputs/local_context/uav_a03_translation_augmentation/UAV-A03_visual-comparison.png`.

**Final result:** small source-window translation changed the severe-class
tradeoff but did not provide a stable, cross-event benefit that could satisfy
the preregistered final rule. Keep the training pipeline unchanged.

## UAV-A04 — Zoom and resolution degradation

**Status:** `COMPLETE`

**Protocol exception approved by Miguel on 2026-08-03:** use only the fixed
TRAIN-30% subset (207 buildings); do not run TRAIN-10% or TRAIN-20%. This
continues the approved UAV-A01/A02/A03 augmentation-screen boundary and avoids
repeating lower-data screens. The resulting limitation is that UAV-A04 will
not measure how the augmentation effect changes with training-set size.

**Dataset-specific question:** every fixed TRAIN-30% crop is reduced to the
current 96x96 model input, while source crop dimensions and orthomosaic ground
sampling distance vary. A model may therefore become sensitive to apparent
building scale or to the amount of fine roof detail available. Train-only zoom
or realistic resolution degradation may improve cross-orthomosaic robustness,
but zoom-in can remove label-bearing building evidence and degradation can
erase minority-class damage cues.

**Separation from earlier and later questions:** UAV-A04 changes apparent
scale or detail randomly during training. It does not add an independent crop
translation, because UAV-A03 rejected that treatment. It also does not test a
fixed physical GSD, deterministic 2/3 cm-per-pixel normalization, larger model
inputs, or multi-scale inference; those remain separate UAV-P07 or UAV-P06
questions.

**Fixed boundary:** reuse the same 207 TRAIN-30% buildings, 331-building fixed
cross-orthomosaic development evaluation set, leakage groups, 96x96
padded-bilinear renderer, original 0% crop, original polygon, UAV-P01 alpha
handling, normalization, `SmallDamageCNN`, optimization, and clean evaluation
used by UAV-P06/A01/A02/A03. No internal-test row, official-Test source, or
reserved final event may be read. Historical no-augmentation predictions may
be reused only after byte-level rendering and full configuration equivalence
pass.

**Transform definitions:** a zoom factor of 1.0 leaves the source window
unchanged. Values above 1.0 reduce the centered source window and make the
building appear larger; values below 1.0 expand the centered source window
and make it appear smaller. No independent horizontal or vertical shift is
sampled. Real neighboring source pixels are read for zoom-out, and alpha-
invalid or out-of-bounds pixels remain black. Random draws are reproducible
from seed, epoch, and sample ID and are shared across nested zoom ranges before
scaling.

Registered variants:

- none;
- centered zoom 0.95–1.05;
- centered zoom 0.90–1.10;
- centered zoom 0.80–1.20;
- realistic downsample–upsample augmentation, with its range frozen from a
  TRAIN-only source-resolution audit before classifier results;
- best zoom plus resolution degradation, screened only if both individual
  components pass their preregistered screen gates.

**Pretraining audit and safety gate:** audit all fixed TRAIN-30% buildings at
the extreme zoom factors before training. A zoom range may train only when at
least 95% of all buildings retain at least 90% of the released polygon at the
worst zoom-in extreme, at least 90% of both `major damage` and `destroyed`
buildings meet that threshold, and no building retains less than 80%. Report
the complete retention distribution, changed-sample fraction, native crop
size, TRAIN-only GSD evidence when available, event/class effects, invalid-
pixel behavior, and the same representative buildings across all variants.
An ungrounded resolution-degradation range is `BLOCKED` rather than invented.

**TRAIN-only resolution range frozen before classifier results:** the two
training orthomosaics use projected UTM coordinates and have square pixels of
3.0678 and 4.0924 cm/pixel. Their best-to-worst resolution ratio is 0.7496.
Therefore, the single registered degradation candidate randomly reduces the
96-pixel rendered content to a factor in 0.75–1.00 (a minimum long side of 72
pixels) and restores it to 96 using bilinear interpolation; alpha/validity is
resized with nearest-neighbor and invalid or padded pixels are restored to
black. No second degradation intensity is registered. Fixed-evaluation GSD
values do not define this range.

**Classifier screen:** use paired seeds 17, 29, and 43. A candidate is eligible
only with a positive mean paired equal-event macro-F1 difference, at least two
of three seed wins, no mean `major damage` or `destroyed` recall drop greater
than 0.05, and a passed audit. Rank safe zoom ranges before considering the
conditional combined variant. Promote at most one overall screen leader.

**Final KEEP rule and staged stop:** seeds 59 and 71 are allowed only when the
overall screen leader won all three initial paired seeds, because the final
rule requires all five wins. `KEEP` additionally requires a paired macro-F1
95% confidence interval entirely above zero, improvement in both Ian and Ida,
no severe-class recall guardrail violation, and no material small-building or
resolution-bin regression. If any condition becomes unreachable, stop the
remaining conditional runs as non-decisive.

### Pretraining audit result

| Variant | Buildings retaining >=90% | Major pass | Destroyed pass | Minimum retention | Outcome |
|---|---:|---:|---:|---:|---|
| Zoom 0.95–1.05 | 207/207 | 38/38 | 20/20 | 91.97% | Train |
| Zoom 0.90–1.10 | 178/207 | 33/38 | 19/20 | 83.74% | `REJECT BEFORE TRAINING` |
| Zoom 0.80–1.20 | 121/207 | 20/38 | 8/20 | 70.36% | `REJECT BEFORE TRAINING` |

The 10% zoom failed the population and major-damage gates. The 20% zoom
failed every retention gate and was particularly unsafe for destroyed
buildings. The TRAIN-only GSD audit passed and enabled the single 0.75–1.00
resolution-degradation candidate.

### Three-seed classifier screen

| Variant | Macro F1 | Paired delta [95% CI] | Seed wins | Major recall | Destroyed recall | Small-building F1 |
|---|---:|---:|---:|---:|---:|---:|
| None | 0.4004 | Reference | — | 0.5381 | **0.3268** | **0.1167** |
| Zoom 0.95–1.05 | **0.4071** | +0.0067 [−0.0151, +0.0286] | 2/3 | **0.6365** | 0.3148 | 0.1056 |
| Resolution 0.75–1.00 | 0.3960 | −0.0044 [−0.0353, +0.0266] | 1/3 | 0.5889 | **0.3685** | **0.1167** |

Resolution degradation failed the screen and did not open the conditional
combined candidate. Safe zoom improved Ian macro F1 from 0.4032 to 0.4178 but
reduced Ida from 0.3975 to 0.3964. It increased major recall by 9.84 points,
reduced destroyed recall by 1.21 points, and reduced small-building macro F1
by 1.11 points.

Safe zoom had already lost one of the three paired screen seeds. Because the
registered final rule required all five wins, seeds 59 and 71 could not make
`KEEP` reachable and were stopped as non-decisive.

Independent validation recalculated 198 metric values from 2,979 predictions
in nine payloads. The maximum absolute difference was 2.88e-8 with a 1e-7
tolerance. Initialization, probability, metric, alpha, leakage, and prohibited-
data-boundary checks passed.

**Evidence:**

- `docs/preprocessing/uav_a04_zoom_resolution_augmentation.md`
- `reports/preprocessing/uav_a04_zoom_resolution_augmentation/summary.json`
- `reports/preprocessing/uav_a04_zoom_resolution_augmentation/final_validation.json`
- `reports/preprocessing/uav_a04_zoom_resolution_augmentation/audit_summary.json`
- `reports/preprocessing/uav_a04_zoom_resolution_augmentation/screen_variant_comparison.csv`
- `reports/preprocessing/uav_a04_zoom_resolution_augmentation/screen_paired_differences.csv`
- `docs/assets/uav-preprocessing/UAV-A04_metric-comparison.png`
- `docs/assets/uav-preprocessing/UAV-A04_confusion-matrix.png`

The source-image comparison remains local and ignored at
`outputs/local_context/uav_a04_zoom_resolution_augmentation/UAV-A04_visual-comparison.png`.

**Final result:** `REJECT` all tested UAV-A04 augmentation and retain none.
The safe zoom gain was small and uncertain, reversed by event, lost one paired
seed, and shifted severe-class recognition away from destroyed. Resolution
degradation reduced the primary metric. The result does not decide the
separate UAV-P07 deterministic physical-GSD question.

## UAV-A05 — Synthetic shadows

**Source and rationale:** Fan (2026) motivates illumination and shadow robustness. Moderate synthetic shadows may improve robustness when roofs or debris are partly obscured; large opaque shadows may remove target signal.

Variants:

- none;
- soft shadow over 10–25% of crop;
- soft/moderate shadow over 25–50%;
- direction and opacity constrained to observed UAV conditions.

**Image:** `docs/assets/uav-preprocessing/UAV-A05_visual-comparison.png`.

| Variant | Macro F1 | Naturally shadowed-crop performance | Non-shadowed performance |
|---|---:|---:|---:|
| None | — | — | — |
| 10–25% shadow | — | — | — |
| 25–50% shadow | — | — | — |
| Observed-condition shadow | — | — | — |

**Decision at the 2026-09-01 freeze:** formal one-seed result remains
`NEEDS FULL DATA — INCONCLUSIVE`; the row is operationally scope-closed and
excluded without running seeds 29/43. It is not relabelled as `REJECT` because
major/destroyed recall and dangerous false negatives moved favorably.

## UAV-A07 — Mild Gaussian noise

**Status:** `CLOSED BY OWNER — NO LATER SEED`

**Formal scientific decision:** `NEEDS FULL DATA — LARGE DETERIORATION`.

**Operational pipeline decision:** `REJECT`; retain R160 without Gaussian
noise.

**Problem and hypothesis:** source-specific sensor and resampling texture may
become a shortcut. A single mild TRAIN-only Gaussian perturbation may improve
robustness without obscuring roof breaks or debris. This is augmentation, not
denoising, and does not reintroduce the rejected median 3×3 step.

Miguel authorized one level only and no parameter sweep. A robust smooth-region
noise estimate used all 2,270 TRAIN R160 images and zero VALIDATION images. The
TRAIN 75th percentile was 1.32608 uint8 levels, so the frozen conservative rule
selected its ceiling: **σ=2/255**, applied with probability 0.5 only to
alpha-valid RGB. Alpha-invalid pixels remain black; targets are unchanged.

At deterministic epoch 0, 49.0% of TRAIN cases receive noise. Among applied
cases, 99.09% of valid pixels change in at least one channel and the RGB RMSE
is 2.01537 uint8 levels. All sources and classes, including 322 major and 207
destroyed TRAIN buildings, are represented in the audit. The real YOLO loader
changes TRAIN RGB while keeping validity, boxes, and masks bit-exact;
VALIDATION remains bit-exact to R160.

The common 20-sample TRAIN sheet shows an intentionally subtle effect and no
invalid-pixel leakage. Miguel approved it on 2026-08-21. No external
search, model, epoch, or candidate metric was used.

On 2026-08-24 Miguel selected this as the next logical candidate after
reviewing the completed ROT3 three-seed screen. ROT3 remains `NEEDS FULL DATA
— INCONCLUSIVE`, receives no additional seed, and does not change the
pipeline. The Gaussian timing configuration and fail-closed runner pass a
zero-epoch preflight over all 3,242 frozen cases: 2,270 TRAIN, 972 VALIDATION,
model not loaded, zero epochs, and Hurricane Laura 0/0. This activation does
not authorize the timing epoch or scientific training. The next gate is
separate authorization for exactly one metric-blind CPU timing epoch, seed
17, R160, batch 16.

That timing epoch and the separately authorized seed-17 scientific run later
completed. The scientific run used 30 epochs/checkpoints and all 570
checkpoint-threshold evaluations, selecting epoch 27 and confidence 0.65.
Equal-source macro F1 changed −0.02336 against paired R160, beyond the frozen
−0.01943 deterioration boundary, and 4/5 sources declined. Pooled macro F1,
weighted F1, balanced accuracy, severe-class safety, and segmentation moved
slightly in the favorable direction, so the formal automated label remains
mixed rather than an automatic `REJECT`.

Miguel reviewed that tradeoff on 2026-08-30 and closed Gaussian as an
operational `REJECT`. This does not rewrite the measured formal label. It
means σ=2 noise is excluded from the pipeline, R160 remains unchanged, no
Gaussian seed 29/43/59/71 will be run, and the active preparation moves to the
R160/flips five-seed confirmation without authorizing training.

Evidence:

- `docs/preprocessing/yolov8_uav_advisor_augmentations.md`
- `configs/yolov8_uav_advisor_augmentations.json`
- `reports/yolov8_uav/Y8-UAV-ADVISOR-AUGMENTATIONS-v1/no_training_audit.json`
- `reports/yolov8_uav/Y8-UAV-ADVISOR-AUGMENTATIONS-v1/loader_integration_audit.json`
- `reports/yolov8_uav/Y8-UAV-A07-GAUSSIAN-R160/summary.json`
- `reports/yolov8_uav/Y8-UAV-A07-GAUSSIAN-R160/comparison_to_r160_seed17.json`
- `docs/preprocessing/yolov8_uav_r160_flips_five_seed_confirmation.md`

# Additional modality

## UAV-M01 — DSM height and slope channels

**Hypothesis:** local height and slope may expose roof collapse or major structural deformation unavailable from RGB alone.

Because DSM exists for only part of the UAV data, use a separately documented matched subset.

Variants:

- RGB-only matched-subset baseline;
- RGB plus normalized height;
- RGB plus slope;
- RGB plus height and slope;
- separate RGB and DSM encoders with feature fusion.

**Image:** `docs/assets/uav-preprocessing/UAV-M01_visual-comparison.png`.

| Variant | Matched-subset macro F1 | Major/destroyed F1 | Coverage limitation |
|---|---:|---:|---|
| RGB | — | — | — |
| RGB + height | — | — | — |
| RGB + slope | — | — | — |
| RGB + height + slope | — | — | — |
| Two encoders | — | — | — |

**Decision:** `BLOCKED`, not rejected. The current local inventory has zero
matched DSM for all five RGB sources. This remains a separate multimodal
advisor question and requires matched data plus a new protocol.

# Experiment run log

Add one row for each executed run or grouped experiment and link the configuration/result artifact when available.

| Date | Run ID | Step | Dataset subset | Model/config | Seeds | Result artifact | Outcome |
|---|---|---|---|---|---|---|---|
| 2026-07-31 | UAV-P04-EXP-01 | UAV-P04 | Historical nested TRAIN 10/20/30% | Descriptive ROI/context composition audit; no model | N/A | Superseded local exploratory archive | +10% provisional candidate; `NEEDS FULL DATA` |
| 2026-07-31 | UAV-P04-EXP-02 | UAV-P04 | Bidirectional Ian↔Ida LOOO; nested TRAIN 10/20/30%; fixed held-out VAL | Frozen four-block CNN, 96×96, 25 epochs, final-epoch checkpoint | 17, 29, 43; finalists +59, +71 | Superseded local exploratory archive | 0% provisional TRAIN-30% reference after guardrail; no stable winner; `NEEDS FULL DATA` |
| 2026-07-31 | UAV-P04-EXP-03 | UAV-P04 | Fixed historical TRAIN-30%; fixed stratified 30% evaluation from two additional official-Train orthomosaics | Same frozen four-block CNN, 96×96, 25 epochs, final-epoch checkpoint; 0% vs masked vs +12.5% | 17, 29, 43, 59, 71 | `reports/preprocessing/uav_p04_tiebreak/summary.json` | No added treatment proved better; 0% `KEEP` |
| 2026-08-01 | UAV-P05-EXP-01 | UAV-P05 | Geometry: fixed TRAIN-30% n=207; classifier: nested TRAIN-10% n=69 with fixed evaluation n=331 | Same frozen four-block CNN, 96×96, 25 epochs; original 0% vs corrected oracle vs original +10% | 17, 29, 43 | `reports/preprocessing/uav_p05_polygon_alignment/classifier_summary.json` | Material geometry error, but both treatments failed the classifier gate; `REJECT` |
| 2026-08-02 | UAV-P06-EXP-01 | UAV-P06 | Fixed TRAIN-30% n=207; fixed cross-orthomosaic evaluation n=331 | 96 vs 256/384/512/768 padded-bilinear; frozen CNN, 25 epochs; 1024 audit-only | 17, 29, 43; 96 runs reused after equivalence proof | `reports/preprocessing/uav_p06_input_resolution/summary.json` | No larger size passed the promotion gate; 96×96 `KEEP` |
| 2026-08-02 | UAV-A01-EXP-01 | UAV-A01 | Fixed TRAIN-30% n=207; fixed cross-orthomosaic evaluation n=331 | None vs H flip vs H/V flips vs eight exact symmetries; continuous ±15°/±40° geometry-gated | 17, 29, 43; no finalist extension | `reports/preprocessing/uav_a01_geometric_augmentation/summary.json` | No exact variant improved macro F1; continuous angles clipped targets; `REJECT` |
| 2026-08-02 | UAV-A02-EXP-01 | UAV-A02 | Fixed TRAIN-30% n=207; fixed cross-orthomosaic evaluation n=331 | None vs cumulative mild brightness/contrast/gamma/saturation; train-only, validity-preserving | 17, 29, 43; brightness+contrast +59, +71 | `reports/preprocessing/uav_a02_photometric_augmentation/summary.json` | Finalist improved mean macro F1 but failed uncertainty and destroyed-recall guardrails; `REJECT` |
| 2026-08-03 | UAV-A03-EXP-01 | UAV-A03 | Geometry: fixed TRAIN-30% n=207; classifier: same TRAIN-30% with fixed evaluation n=331 | None vs source-window translation ±2%/±5%; ±10% geometry-gated; crop-and-resize deferred to UAV-A04 | 17, 29, 43; extension stopped as non-decisive | `reports/preprocessing/uav_a03_translation_augmentation/summary.json` | ±10% unsafe; ±2% failed screen; ±5% could not reach all-five-seed rule; `REJECT` |
| 2026-08-03 | UAV-A04-EXP-01 | UAV-A04 | Geometry/GSD: fixed TRAIN-30% n=207; classifier: same TRAIN-30% with fixed evaluation n=331 | None vs centered zoom ±5%; ±10%/±20% geometry-gated; realistic resolution 0.75–1.00; combined conditional | 17, 29, 43; extension stopped as non-decisive | `reports/preprocessing/uav_a04_zoom_resolution_augmentation/summary.json` | ±10%/±20% unsafe; resolution failed screen; ±5% lost one seed and reversed by event; `REJECT` |
| 2026-08-03 | UAV-XE-01 | Cross-event protocol | Existing 538-row development manifest; Ian↔Ida diagnostic folds only | Metadata-only fold builder and leakage audit; no model and no imagery reads | N/A | `docs/preprocessing/uav_cross_event_validation_protocol.md` | Protocol ready; only two development events and no declared final event, so `NEEDS FULL DATA` |
| 2026-08-04 | UAV-XE-01-EXP-01 | Cross-event manifest expansion | 1,256 buildings; Ian, Ida, and explicitly approved Idalia | Source-scoped IDs, UAV-P01 alpha rule, exact hashes, pHash≤6 candidate review, three leave-one-event-out folds | N/A | `docs/preprocessing/uav_cross_event_validation_protocol.md` | Group isolation passes; final event undeclared and Idalia has only 2 destroyed buildings, so `NEEDS FULL DATA` |
| 2026-08-05 | Y8-UAV-FINAL-EVENT-SEAL-v1 | Final-event declaration and development guard | Hurricane Laura reserved; three existing development manifests audited | Catalogue-metadata suitability check, fail-closed event/source guard, zero source-data reads | N/A | `configs/yolov8_uav_final_event_seal.json`; `docs/preprocessing/yolov8_uav_protocol.md` | Laura declared and absent from development; `UAV-XE-01` still `NEEDS FULL DATA` only because of Idalia minority support |
| 2026-08-11 | Y8-UAV-P10-3SEED | YOLOv8 resolution and context-margin screen | Full fixed development set: 2,270 train / 972 validation across five sources | YOLOv8n-seg; baseline 96 px/0% vs R160 vs 96 px/+10%; 30 epochs; paired selection; zero augmentation | 17, 29, 43 | `reports/yolov8_uav/Y8-UAV-P10/phase10_three_seed_screen.json`; `docs/preprocessing/yolov8_uav_phase10_multiseed_conclusion.md` | R160 and M10 pass the three-seed screen as `NEEDS FULL DATA`; R160 is the provisional phase-11 base. This YOLO-specific result does not overwrite the small-CNN UAV-P04/P06 `KEEP` decisions; five-seed confirmation is pending |
| 2026-08-11 | Y8-UAV-P11-PRETRAIN | Superseded YOLOv8 augmentation technical pilot | Full fixed R160 development set: 2,270 train / 972 validation across five sources | Separate flips, exact right-angle rotations, contrast ±10%, brightness ±10%, and model-canvas translation ±5%; train-only; alpha-aligned | 17 timing only; no scientific run | `reports/yolov8_uav/Y8-UAV-P11/pretraining_audit.json`; `docs/preprocessing/yolov8_uav_phase11_pretraining_audit.md` | Visual, geometry, leakage, validity, and timing checks remain technical evidence, but the scope does not faithfully reproduce the full historical registry. Metrics are prohibited, no full run was started, and the configured scientific sequence is superseded |
| 2026-08-11 | Y8-UAV-REGISTRY-REPEAT-v1 | Approved full-registry YOLO reevaluation scope | Frozen full development set: 2,270 train / 972 validation across five sources | All `REJECT`, `NEEDS FULL DATA`, `PENDING`, and `BLOCKED` treatments in UAV-P0X/A0X/M0X; exact historical definitions; one variable at a time; UAV-P01 fixed | Initial paired seed 17 for every candidate; 29/43 only after future review; finalists optionally +59/+71 | `outputs/local_context/yolov8_uav_execution_plan.md` | Scope and staged one-seed protocol approved by Miguel. One seed cannot produce `KEEP`; inconclusive candidates are explicitly marked for possible future seeds. Inventory, thresholds, equivalence, visual, safety, and time audits must precede training; no full phase-11 run is authorized yet |
| 2026-08-11 | Y8-UAV-REGISTRY-REPEAT-v1-PREP | Full-registry pretraining preparation | Frozen full development set: 2,270 train / 972 validation across five sources | 67-row matrix; B00 variability thresholds; RGB/GSD/alignment/DSM inventory; P00 population effect; equivalence, visual, geometry, alpha, leakage, Laura, and conservative cost gates | No model training | `docs/preprocessing/yolov8_uav_phase11_registry_preparation.md`; `reports/yolov8_uav/Y8-UAV-REGISTRY-REPEAT-v1/pretraining_inventory.json`; `reports/yolov8_uav/Y8-UAV-REGISTRY-REPEAT-v1/candidate_matrix.csv` | Six unsafe geometric candidates `REJECT` by gate. Miguel froze P00 evaluation, exact P07 2–6 cm/pixel repetition, M01 blocked without download, and the six runnable P09/A03/A05 parameter definitions. Trainer integration and run-time approvals remain. No scientific run started |
| 2026-08-11 | Y8-UAV-P11-PARAMETER-PROPOSALS-v1 | TRAIN-only parameter audit | All 2,270 frozen TRAIN buildings; zero VALIDATION/final-event reads | P09 exterior blur/attenuation grid; adaptive A03 crop90/crop80 geometry; A05 dark-region proxy and two synthetic shadow parameter ranges | No model training | `docs/preprocessing/yolov8_uav_phase11_parameter_proposals.md`; `reports/yolov8_uav/Y8-UAV-REGISTRY-REPEAT-v1/parameter_proposals.json`; `reports/yolov8_uav/Y8-UAV-REGISTRY-REPEAT-v1/parameter_proposal_group_summary.csv` | `APPROVED_FROZEN`: P09 radius 3 px and multiplier 0.50; adaptive crop90/crop80; and two synthetic shadows approved by Miguel. Observed-condition shadow remains blocked because the proxy is confounded. No timing or scientific run authorized |
| 2026-08-11 | Y8-UAV-P11-FROZEN-IMPLEMENTATION-v1 | No-training implementation audit | P09: all 3,242 effective buildings; A03: all 2,270 TRAIN buildings and 18,160 direction cells per variant; A05: 6,810 deterministic TRAIN draws per variant | Six frozen P09/A03/A05 transforms through the validity-aware YOLO loader; approved A03 single-polygon safety prefix; same 20 TRAIN visual cases | No model or epoch | `docs/preprocessing/yolov8_uav_phase11_frozen_implementation.md`; `reports/yolov8_uav/Y8-UAV-REGISTRY-REPEAT-v1/frozen_implementation_audit.json`; `reports/yolov8_uav/Y8-UAV-REGISTRY-REPEAT-v1/frozen_loader_integration_audit.json` | `PASS — NEEDS TIMING APPROVAL`: all alpha, role, geometry, determinism, minority-class, cache, visual, and real loader checks pass. Laura reads/references zero. Observed-condition shadow and all model execution remain blocked |
| 2026-08-13 | Y8-UAV-P11-ONE-CANDIDATE-PER-CHAT-v1 | Phase-11 execution policy | Same frozen full development set; no data or model opened for this policy change | One logical candidate per chat; close and review before advancing; exact-equivalence reuse only; P00 deferred by owner priority; P01 fixed; P02 auto-contrast first active candidate | No model or epoch | `outputs/local_context/yolov8_uav_phase11_individual_candidate_workflow.md`; `outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json`; `docs/preprocessing/yolov8_uav_phase11_registry_preparation.md` | `READY TO START P02 PREPARATION ONLY`: no timing or scientific run authorized; the study will not claim that every historical candidate was rerun |
| 2026-08-14 | Y8-UAV-P03-MEDIAN3-DEFINITION-v1 | P03 individual definition | Frozen B00-96 development inputs; no candidate audit or model result yet | OpenCV median 3x3 on B00-96, then restore alpha-invalid black; same deterministic treatment in TRAIN/VALIDATION | No model or epoch | `configs/yolov8_uav_phase11_p03_median3.json`; `docs/preprocessing/yolov8_uav_phase11_p03_median3.md` | `DEFINITION APPROVED — NO-TRAINING AUDIT READY`; stronger smoother than historical native-stage P03; timing, scientific training, and P04 remain unauthorized |
| 2026-08-14 | Y8-UAV-P03-MEDIAN3-AUDIT-v1 | P03 individual no-training audit | All 3,242 frozen B00-96 development inputs; loader checks on 20 TRAIN and 20 VALIDATION cases | OpenCV median 3x3 on B00-96; complete pixel-effect, minority, alpha, identity, grouping, loader, and Laura checks | No model or epoch | `reports/yolov8_uav/Y8-UAV-P03-MEDIAN3/no_training_audit.json`; `reports/yolov8_uav/Y8-UAV-P03-MEDIAN3/loader_integration_audit.json` | `PASS — NEEDS TIMING AUTHORIZATION`; all crops changed, median high-frequency ratio 0.6374 overall and 0.6002 severe; scientific decision `PENDING` |
| 2026-08-14 | Y8-UAV-P03-MEDIAN3-TIMING-AUTH-v1 | P03 timing authorization | Frozen 2,270 TRAIN / 972 VALIDATION development population | Exactly one CPU timing epoch; 96 px, batch 16, seed 17; console metrics prohibited | One timing epoch authorized, not yet executed | `configs/yolov8_uav_phase11_p03_median3.json`; `scripts/run_yolov8_uav_phase11_p03_timing.py` | `TIMING AUTHORIZED NOT STARTED`; no scientific training, later seed, or P04 authorization |
| 2026-08-14 | Y8-UAV-P03-MEDIAN3-TIMING-v1 | P03 timing result | Frozen 2,270 TRAIN / 972 VALIDATION development population | Exactly one CPU timing epoch; 96 px, batch 16, seed 17; frozen P03; console metrics prohibited | One timing epoch completed | `reports/yolov8_uav/Y8-UAV-P03-MEDIAN3/timing_epoch.json` | `PASS — WITHIN TARGET`; 67.6739 s measured epoch, 104.7479 s total wall, 33.83695 min projected for 30 epochs; metrics unused; scientific run and P04 unauthorized |
| 2026-08-14 | Y8-UAV-P03-MEDIAN3-SCIENTIFIC-AUTH-v1 | P03 scientific authorization | Frozen 2,270 TRAIN / 972 VALIDATION development population | Exactly one controlled 30-epoch comparison against B00; 96 px, batch 16, seed 17; frozen P03 in TRAIN/VALIDATION; zero extra augmentation | One 30-epoch seed-17 run authorized, not yet executed | `configs/yolov8_uav_phase11_p03_median3.json`; `scripts/run_yolov8_uav_phase11_p03_scientific.py` | `SCIENTIFIC SEED17 AUTHORIZED NOT STARTED`; later seeds, P04, Laura access, and one-seed `KEEP` remain prohibited |
| 2026-08-14 | Y8-UAV-P03-MEDIAN3-SCIENTIFIC-v1 | P03 seed-17 scientific result | Frozen 2,270 TRAIN / 972 VALIDATION development population | OpenCV median 3x3 on B00-96 in TRAIN/VALIDATION; 30 epochs; all 570 checkpoint/threshold pairs | Seed 17, 30 epochs completed; selected epoch 24 and confidence 0.65 | `reports/yolov8_uav/Y8-UAV-P03-MEDIAN3/summary.json`; `reports/yolov8_uav/Y8-UAV-P03-MEDIAN3/comparison_to_b00_seed17.json` | `NEEDS FULL DATA — INCONCLUSIVE`; equal-source macro F1 -0.00368, 2/5 sources improve, major recall -0.11594, dangerous FN +16; retain historical `REJECT` in practice and await Miguel closure |
| 2026-08-14 | Y8-UAV-P03-MEDIAN3-CLOSURE-v1 | P03 owner closure | Completed seed-17 evidence and frozen reports | No new computation; owner review of the preregistered result and severe-class guardrail | No additional seed | `configs/yolov8_uav_phase11_p03_median3.json`; `docs/preprocessing/yolov8_uav_phase11_p03_median3.md` | `CLOSED — REJECT IN PIPELINE`; formal one-seed result remains `NEEDS FULL DATA — INCONCLUSIVE`, median 3x3 remains excluded, no later P03 seed or P04 preparation authorized |
| 2026-08-14 | Y8-UAV-P04-MASK-PREP-v1 | P04 masked-building preparation and superseded first loader attempt | Frozen 2,270 TRAIN / 972 VALIDATION development population | V1 static audit passed 3,242 cases; first real-loader TRAIN comparison exposed 146 boundary-pixel differences caused by Ultralytics' 1,000-point float32 label resampling | No model or epoch | `configs/yolov8_uav_phase11_p04_mask.json`; `docs/preprocessing/yolov8_uav_phase11_p04_mask.md` | `SUPERSEDED BEFORE LOADER PASS`; no timing or scientific decision allowed |
| 2026-08-14 | Y8-UAV-P04-MASK-PREP-v2 | Exact-label P04 loader correction | Same frozen population; exact hash-verified B00 YOLO labels | Read and cache exact label text before black-exterior masking; reject non-B00-96 canvas; v1 static report cannot open v2 loader gate | No model or epoch | `scripts/yolov8_uav_phase11_p04_mask.py`; `scripts/audit_yolov8_uav_phase11_p04_mask.py`; `scripts/audit_yolov8_uav_phase11_p04_mask_loader.py`; `tests/test_yolov8_uav_phase11_p04_mask.py` | `V2 NO-TRAINING RERUN REQUIRED`; previously failing sample now zero RGB mismatch and bit-exact targets |
| 2026-08-14 | Y8-UAV-P04-MASK-AUDIT-v2 | Corrected P04 individual no-training audit | All 3,242 frozen B00-96 inputs; loader checks on 20 TRAIN and 20 VALIDATION cases | Exact frozen label mask; full pixel-effect, minority, alpha, identity, grouping, loader, and Laura checks | No model or epoch | `reports/yolov8_uav/Y8-UAV-P04-MASK/no_training_audit.json`; `reports/yolov8_uav/Y8-UAV-P04-MASK/loader_integration_audit.json` | `PASS — NEEDS TIMING AUTHORIZATION`; 3,173 crops change, building RGB is exact, all valid exterior becomes black, and real-loader targets are bit-exact to B00 |
| 2026-08-14 | Y8-UAV-P04-MASK-TIMING-AUTH-v2 | P04 timing authorization | Frozen 2,270 TRAIN / 972 VALIDATION development population | Exactly one CPU timing epoch; 96 px, batch 16, seed 17; console metrics prohibited | One timing epoch authorized, not yet executed | `configs/yolov8_uav_phase11_p04_mask.json`; `scripts/run_yolov8_uav_phase11_p04_timing.py` | `TIMING AUTHORIZED NOT STARTED`; no scientific training, repeat timing, later P04 candidate, or Laura access |
| 2026-08-14 | Y8-UAV-P04-MASK-TIMING-ATTEMPT-01 | Blocked P04 timing attempt and integration correction | Frozen population was validated; no training directory was created | Shared runner omitted `p04_masked_building_b00` from the deterministic VALIDATION allowlist and P04 validator dispatch; corrected connections are exercised in preflight | Local model weights opened; 0 epochs, 0 batches, 0 checkpoints | `reports/yolov8_uav/Y8-UAV-P04-MASK/timing_attempt_01_failure.json`; `scripts/run_yolov8_uav_phase9_baseline.py`; `scripts/run_yolov8_uav_phase11_p04_timing.py`; `tests/test_yolov8_uav_phase11_p04_mask.py` | `BLOCKED BEFORE EPOCH — NEEDS REAUTHORIZATION`; 45 tests and 3,242-sample preflight pass after correction; no retry or scientific run authorized |
| 2026-08-15 | Y8-UAV-P04-MASK-SCIENTIFIC-AUTH-v2 | P04 scientific authorization with explicit timing bypass | Frozen 2,270 TRAIN / 972 VALIDATION development population | Exactly one controlled 30-epoch comparison against B00; 96 px, batch 16, seed 17; exact P04 v2 in TRAIN/VALIDATION; zero extra augmentation; no candidate-specific timing estimate | One 30-epoch seed-17 run authorized, not yet executed | `configs/yolov8_uav_phase11_p04_mask.json`; `scripts/run_yolov8_uav_phase11_p04_scientific.py`; `outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json` | `SCIENTIFIC SEED17 AUTHORIZED — TIMING BYPASSED`; preflight passes with 3,242 samples, 0 model loads/epochs and Laura sealed; later seeds, another candidate, and one-seed `KEEP` prohibited |
| 2026-08-15 | Y8-UAV-P04-MASK-SCIENTIFIC-v2 | P04 seed-17 scientific result | Frozen 2,270 TRAIN / 972 VALIDATION development population | Exact black polygon exterior in TRAIN/VALIDATION; 30 epochs; all 570 checkpoint/threshold pairs | Seed 17, 30 epochs completed; selected epoch 16 and confidence 0.60 | `reports/yolov8_uav/Y8-UAV-P04-MASK/summary.json`; `reports/yolov8_uav/Y8-UAV-P04-MASK/comparison_to_b00_seed17.json` | `NEEDS FULL DATA — INCONCLUSIVE`; equal-source macro F1 -0.00389, pooled macro F1 -0.02504, 4/5 sources nonnegative, severe recall +0.04386, dangerous FN -10, foreground mIoU +0.05857; one seed cannot `KEEP`; at scientific completion P04 required owner closure, recorded in the following row |
| 2026-08-15 | Y8-UAV-P04-MASK-CLOSURE-v2 | P04 owner closure | Completed seed-17 evidence and frozen reports | No new computation; owner review of primary classification, source heterogeneity, severe-safety counter-signal, and segmentation gains | No additional seed | `configs/yolov8_uav_phase11_p04_mask.json`; `docs/preprocessing/yolov8_uav_phase11_p04_mask.md`; `outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json` | `CLOSED — REJECT MASKING, RETAIN B00`; formal one-seed result remains `NEEDS FULL DATA — INCONCLUSIVE`, severe-safety signal retained as future evidence, no later seed or next candidate authorized |
| 2026-08-16 | Y8-UAV-P04-M10-REUSE-AUTH-v1 | P04 margin +10% reuse authorization | Frozen 2,270 TRAIN / 972 VALIDATION development population | No new computation authorized; explanation and pre-training gates only | Existing paired seeds 17, 29, 43 | `outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json` | Miguel authorized `Y8-UAV-P04-M10` as the single phase-11 candidate for this chat and explicitly withheld authorization for any timing epoch, scientific run, additional seed, or next candidate |
| 2026-08-16 | Y8-UAV-P04-M10-EQUIVALENCE-v1 | P04 margin +10% exact-equivalence audit | Frozen 2,270 TRAIN / 972 VALIDATION development population; no dataset rebuilt | Metadata and hash audit only; no model loaded and no epoch run | Reuses existing paired seeds 17, 29, 43 | `outputs/local_context/yolov8_uav_phase11_p04_m10/equivalence_audit.json` | `EXACT_EQUIVALENCE_CONFIRMED` (13/13 checks). Definition, 96 px input, `Y8-UAV-B00` control, `Y8-UAV-PROTOCOL-v1`, 30 epochs, batch 16, CPU, AMP off, zero augmentation, frozen 3,242 population, UAV-P01 alpha policy and the sealed final event all match; M10 and B00 materialized-manifest SHA-256 recomputed and matching. The phase-10 run `Y8-UAV-M10` is therefore reusable without retraining and also resolves the identically defined `Y8-UAV-P05-B10` row |
| 2026-08-16 | Y8-UAV-P04-M10-DECISION-v1 | P04 margin +10% phase-11 decision on reused evidence | Frozen 2,270 TRAIN / 972 VALIDATION development population | Frozen phase-11 rule applied to the existing three-seed evidence; boundary +/-0.01942754 derived from `Y8-UAV-B00` seed variability only | 17, 29, 43 | `reports/yolov8_uav/Y8-UAV-P10/phase10_three_seed_screen.json`; `outputs/local_context/yolov8_uav_phase11_p04_m10/equivalence_audit.json` | `NEEDS FULL DATA - INCONCLUSIVE`. Miguel selected the three-seed mean over the seed-17-only reading: mean equal-source macro F1 delta +0.01219 does not exceed the frozen +0.01943 boundary, the candidate wins 2 of 3 paired seeds, and dangerous false negatives worsen by +2.67. The seed-17-only reading would have cleared the boundary (+0.02716) but discards two completed seeds. Pipeline retains `Y8-UAV-B00` 0%; the pre-existing phase-10 eligibility for five-seed confirmation is unchanged. Limitation recorded: these candidate results already existed and had been read at phase-10 closure, so this row is not blind in the way a freshly executed phase-11 candidate is |
| 2026-08-16 | Y8-UAV-P04-CLOSURE-v1 | UAV-P04 family closure by owner decision | No new data read | No computation; owner decision on the remaining eight margin rows | None | `configs/yolov8_uav_phase11_registry_repeat.json`; `outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json` | `CONCLUDED_BY_OWNER_DECISION`. MASK closed `REJECT`, M10 closed `NEEDS FULL DATA - INCONCLUSIVE`, `Y8-UAV-P04-M125` deferred to the combined margin x resolution experiment only, and the seven remaining margins (M05, M15, M175, M20, M25, M35, M50) deferred by owner priority. Basis: the margin dimension was already swept exhaustively in the historical small-CNN work (294 classifier runs, no stable winner) and the YOLO repetition at +10 percent is inconclusive. Limitation: full historical repetition of UAV-P04 under YOLO cannot be claimed. The small-CNN `KEEP` 0 percent decision is unchanged and the pipeline retains `Y8-UAV-B00` at 0 percent |
| 2026-08-16 | Y8-UAV-P05-CLOSURE-v1 | UAV-P05 family closure | No new data read | No computation; state reconciliation after the M10 reuse | None | `configs/yolov8_uav_phase11_registry_repeat.json` | `CONCLUDED_WITH_ONE_BLOCKED_ROW`. `Y8-UAV-P05-B10` was closed by the same exact reuse of `Y8-UAV-M10`, and `Y8-UAV-P05-ORACLE` remains `BLOCKED_UNIFORM_FIVE_SOURCE_COVERAGE` because the manual alignment files cover only 1,680 of 3,242 buildings across 3 of 5 sources and can never form a uniform five-source treatment. No row of this family is runnable. Limitation: ORACLE is blocked rather than tested, so full historical repetition cannot be claimed. The small-CNN `REJECT` decision is unchanged and the original 0 percent crop is retained |
| 2026-08-16 | Y8-UAV-COMBO-MARGIN-RES-v2 | Registered future combined candidate | No data read | No computation; proposal registration only | None | `outputs/local_context/yolov8_uav_combined_candidates/combo_m10_resolution_proposal.json` | Miguel registered a combined margin x resolution candidate to be raised when the UAV-P06 input-resolution step is taken up: margins +10 and +12.5 percent against inputs 128 and 160 px, testing whether a larger canvas compensates the building detail the margin removes. Not authorized, not added to the frozen 67-row matrix. Open items: seed count (2 requested versus the registered paired 17/29/43), explicit lift of `do_not_combine_with_margin_10`, and the resolution-only control at the chosen input size. Because +12.5 percent will have no 96 px cell, it can only test the simple effect at that resolution while +10 percent can test the interaction |
| 2026-08-16 | Y8-UAV-COMBO-M10-R160-AUTH-v1 | Explicit parallel M10-R160 authorization | Frozen 2,270 TRAIN / 972 VALIDATION development population across five sources | +10% original-polygon context margin, 160 px padded-bilinear canvas, zero augmentation, CPU, AMP off, batch 16, 30 epochs; same R160 control | Paired seeds 17, 29, 43 after one seed-17 timing epoch | `configs/yolov8_uav_phase11_p06_combo_m10_r160.json`; `outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json` | Miguel explicitly authorized this row to run on a separate Apple M2 while M125-R160 runs on his Mac. This is a scoped owner exception to the one-candidate-at-a-time policy and an explicit lift of `do_not_combine_with_margin_10` for this row only. Scientific execution is conditional on a measured projection no greater than 240 minutes per seed. Three seeds cannot produce `KEEP` |
| 2026-08-16 | Y8-UAV-COMBO-M10-R160-PREP-v1 | Portable M10-R160 materialization and no-training audit | All frozen 3,242 development buildings; 2,270 TRAIN / 972 VALIDATION; five sources | Same phase-10 rendering path; +10% margin and 160 px; pre-materialized Pillow 9.0.1 validation targets; portable dataset YAML regenerated on the destination Mac | No model or epoch | `reports/yolov8_uav/Y8-UAV-COMBO-M10-R160/no_training_audit.json`; `reports/yolov8_uav/Y8-UAV-COMBO-M10-R160/no_training_loader_audit.json`; `docs/yolov8_uav_m10_r160_m2_runbook.md` | `PASS — TIMING AUTHORIZED NOT STARTED`. Dataset SHA-256 `7f26f389...d7cd9c9`; manifest SHA-256 `d804e061...cc60599`; 972 evaluation targets SHA-256 `9c183e17...e2bc9c39`. Margin enlarged the source crop and reduced polygon canvas fraction in 3,242/3,242 rows; zero augmentation, leakage, rejected preprocessing, final-event references and final-event reads. A compact M2 transfer archive is prepared without source orthomosaics or the reserved event |
| 2026-08-20 | Y8-UAV-COMBO-M10-R160-TIMING-v1 | M10-R160 timing result on current Apple M2 | Same frozen 3,242 development buildings; 2,270 TRAIN / 972 VALIDATION; five sources | Exactly one seed-17 CPU timing epoch; +10% margin, 160 px, batch 16, AMP off and zero augmentation; quality metrics prohibited | One timing epoch completed | `reports/yolov8_uav/Y8-UAV-COMBO-M10-R160/timing_epoch.json`; `configs/yolov8_uav_phase11_p06_combo_m10_r160.json` | `PASS — WITHIN TARGET`. Miguel clarified that the other-Mac job had not run and explicitly moved the already authorized row to this Apple M2 without changing scientific settings. Epoch including validation/checkpoint: 92.4965 s; wall total: 125.0077 s; 30-epoch projection: 46.24825 min. Metrics were not extracted/interpreted; all safety checks passed and Laura remained 0/0. The preregistered seeds 17/29/43 therefore continued under the existing conditional authorization |
| 2026-08-20 | Y8-UAV-COMBO-M10-R160-THREE-SEED-v1 | M10-R160 paired three-seed result and 2x2 interaction | Frozen 2,270 TRAIN / 972 VALIDATION population across five known UAV sources | +10% original-polygon context at 160 px versus direct R160 control; zero augmentation; 30 epochs, 30 checkpoints and 570 checkpoint/threshold evaluations per seed | Seeds 17, 29, 43 complete; selected epoch/confidence 27/0.60, 28/0.75 and 16/0.50 | `reports/yolov8_uav/Y8-UAV-COMBO-M10-R160/three_seed_comparison_and_interaction.json`; `docs/preprocessing/yolov8_uav_phase11_p06_combo_m10_r160.md` | `NEEDS FULL DATA — INCONCLUSIVE`; the owner closure is recorded in the following row. Mean equal-source macro F1 delta versus R160 is -0.00722, inside the frozen ±0.01943 boundary, with 1/3 paired wins and 3/5 mean-nonnegative sources. Pooled macro F1 +0.00487, balanced accuracy +0.00827, combined major/destroyed recall +0.01316 and dangerous FN -3.00, but coverage -0.00206 and segmentation essentially tied/slightly lower. The diagnostic interaction is -0.01941 on equal-source macro F1 and unstable across seeds. All scientific checks pass; Laura 0/0. Three seeds cannot `KEEP` |
| 2026-08-21 | Y8-UAV-COMBO-M10-R160-CLOSURE-v1 | Owner closure of M10-R160 | Completed paired seeds 17, 29 and 43 and the frozen R160 control; no new data or model reads | No computation; owner review of source-balanced performance, minority-class safety, coverage, segmentation and the diagnostic interaction | No additional seed | `reports/yolov8_uav/Y8-UAV-COMBO-M10-R160/three_seed_comparison_and_interaction.json`; `docs/preprocessing/yolov8_uav_phase11_p06_combo_m10_r160.md`; `outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json` | `CLOSED BY OWNER — DO NOT SELECT M10-R160; RETAIN ZERO-MARGIN R160`. The formal scientific result remains `NEEDS FULL DATA — INCONCLUSIVE`. The 10% margin at 160 px is excluded from the provisional pipeline, and seeds 59/71, repeats and five-seed confirmation are not authorized. No next candidate or Hurricane Laura access is authorized |
| 2026-08-21 | Y8-UAV-P11-SPLIT-CONFLICT-v1 | Phase-11 frozen split versus current strict leakage rule | Existing frozen phase-11 development split only; no data rebuilt or read | Documentation-only conflict registration | None | `docs/preprocessing/yolov8_uav_phase11_p06_combo_m10_r160.md`; `outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json` | `RESOLVED 2026-08-22 — RETAIN FROZEN WITHIN-SOURCE SPLIT`. Miguel explicitly rejected rebuilding or remapping the 2,270 TRAIN / 972 VALIDATION roles and retained the exact split used by the earlier YOLO/R160 experiments. Building identities and confirmed duplicate groups remain disjoint, but different buildings from the same known orthomosaic remain in both roles. Paired comparisons against exact R160 evidence remain valid within this protocol; absolute validation may be optimistic and cannot establish unseen-source, unseen-region, or unseen-event generalization. This decision authorizes no timing, training, additional candidate, or final-event access |
| 2026-08-16 | Y8-UAV-COMBO-M125-R160-CLOSURE-v1 | M125-R160 scientific closure | Frozen 2,270 TRAIN / 972 VALIDATION population; direct control `Y8-UAV-R160` | +12.5% context margin at 160 px; 30 epochs; zero augmentation; same weights and split | Authorized seeds 17 and 29 completed | `reports/yolov8_uav/Y8-UAV-COMBO-M125-R160/seed17/summary.json`; `reports/yolov8_uav/Y8-UAV-COMBO-M125-R160/seed29/summary.json`; `outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json` | `NEEDS FULL DATA — INCONCLUSIVE; REJECT COMBO FOR NOW, RETAIN NORMAL R160`. Mean equal-source macro F1 delta versus R160 was -0.00311 with a 1-1 seed split; only 2/5 sources improved. Pooled classification and severe recall improved, but segmentation and source robustness worsened. The two-seed deviation prevents the frozen win-2-of-3 rule, and this row estimates only the simple margin effect at 160 px, not the margin × resolution interaction |
| 2026-08-16 | Y8-UAV-R160-CLOSURE-v1 | Resolution-only 160 px owner closure | Exact reuse of the frozen three-seed phase-10 screen | Original polygon, zero margin, 160 px padded-bilinear canvas; no retraining | Existing paired seeds 17, 29, 43 | `outputs/local_context/yolov8_uav_phase11_p06_r160/equivalence_audit.json`; `reports/yolov8_uav/Y8-UAV-P10/phase10_three_seed_screen.json` | `CLOSED — RETAIN R160 AS PROVISIONAL PHASE-11 BASE`. Exact equivalence passed 13/13 checks; mean equal-source macro F1 improved +0.04659 with 3/3 paired wins and all five sources nonnegative. This is not `KEEP`: five-seed phase-12 confirmation remains required |
| 2026-08-16 | Y8-UAV-P06-R256-TIMING-AUTH-v1 | Resolution-only R256 timing authorization and zero-epoch validation | Existing frozen R256 materialization: 3,242 total, 2,270 TRAIN / 972 VALIDATION, five sources | Original polygon, zero margin, 256 px padded-bilinear canvas; CPU, AMP off, batch 16, seed 17; exactly one timing epoch; console metrics prohibited | One timing epoch authorized, not started | `configs/yolov8_uav_phase11_p06_r256.json`; `scripts/run_yolov8_uav_phase11_p06_r256_timing.py`; `docs/preprocessing/yolov8_uav_phase11_p06_r256.md` | `PASS VALIDATION — TIMING AUTHORIZED NOT STARTED`. The fresh measurement resolves cost projections straddling the 240-minute hard stop. Miguel explicitly allowed this timing-only job on his Mac while M10-R160 continues on the separate M2. No scientific R256 run, repeat, additional seed, next candidate, metric interpretation or final-event access is authorized |
| 2026-08-16 | Y8-UAV-P06-R256-TIMING-v1 | Resolution-only R256 timing result | Frozen 2,270 TRAIN / 972 VALIDATION population across five sources | Exactly one CPU timing epoch; original polygon, zero margin, 256 px, batch 16, seed 17; console metrics prohibited | One timing epoch completed | `reports/yolov8_uav/Y8-UAV-P06-R256/timing_epoch.json`; `outputs/local_context/yolov8_uav_phase11_p06_r256/timing/repeat_01/` | `PASS — INSIDE APPROVAL BAND`. Epoch including validation/checkpoint: 385.469 s; total wall: 459.004 s; 30-epoch projection: 192.7345 min, below the 240-minute hard stop. All safety checks pass, M10-R160 was untouched, metrics were not extracted/interpreted, and Laura had zero references/reads. Timing authorization consumed; a single 30-epoch seed-17 R256 scientific run now requires separate authorization. Seeds 29/43, another candidate and `KEEP` remain unauthorized |
| 2026-08-16 | Y8-UAV-P06-R256-SCIENTIFIC-AUTH-v1 | Resolution-only R256 scientific authorization and preflight | Frozen 2,270 TRAIN / 972 VALIDATION population across five sources | Exactly one controlled 30-epoch run; original polygon, zero margin, 256 px, batch 16, CPU, AMP off, seed 17, zero augmentation; primary control B00-96 and secondary control R160 | Seed 17 only, authorized not started; preflight 0 epochs | `configs/yolov8_uav_phase11_p06_r256.json`; `scripts/run_yolov8_uav_phase11_p06_r256_scientific.py`; `docs/preprocessing/yolov8_uav_phase11_p06_r256.md` | `PREFLIGHT PASS — SCIENTIFIC SEED17 AUTHORIZED NOT STARTED` at the measured 192.7345-minute projection. Preflight confirms 3,242 samples, 2,270/972 roles, 256 px, zero margin, model not loaded, zero epochs and zero Laura/M10-R160 contact. Seeds 29/43, repeats and other candidates are explicitly unauthorized. The runner consumes authorization before training, refuses partial/existing output and will evaluate all 30 checkpoints and 570 checkpoint/threshold pairs. One seed cannot `KEEP`; owner closure is required afterward |
| 2026-08-17 | Y8-UAV-P06-R256-SCIENTIFIC-v1 | Resolution-only R256 seed-17 scientific result | Frozen 2,270 TRAIN / 972 VALIDATION population across five sources | Original polygon, zero margin, 256 px; 30 epochs and all 570 checkpoint/threshold pairs; primary B00-96 and secondary R160 controls | Seed 17 completed; selected epoch 14, confidence 0.50 | `reports/yolov8_uav/Y8-UAV-P06-R256/seed17/summary.json`; `reports/yolov8_uav/Y8-UAV-P06-R256/seed17/comparison_to_b00_seed17.json`; `reports/yolov8_uav/Y8-UAV-P06-R256/seed17/comparison_to_r160_seed17.json` | `NEEDS FULL DATA — STRONG IMPROVEMENT` versus B00: equal-source macro F1 +0.03810, 5/5 sources positive, major recall +0.02174, destroyed +0.07778 and dangerous FN -9. Versus the active R160 base the trade-off is mixed: equal-source -0.01316 with only 1/5 sources positive and Ft Myers -0.09805; pooled macro F1 +0.00020, severe recall +0.08772 and dangerous FN -20, but minor recall -0.13495, coverage -0.02160, Dice -0.02409 and foreground mIoU -0.02583. One seed cannot `KEEP`. Seeds 29/43 remain unauthorized; they are scientifically justified only to resolve whether this primary-vs-severe-safety trade-off is stable. Otherwise close inconclusive and retain R160 |
| 2026-08-17 | Y8-UAV-P06-R256-LATER-SEEDS-AUTH-v1 | Separate R256 seed-29 and seed-43 authorizations and seed-29 preflight | Same frozen 2,270 TRAIN / 972 VALIDATION population and paired B00/R160 seed controls | Two separate 30-epoch runs in mandatory order 29 then 43; 256 px, zero margin/augmentation, CPU, AMP off, batch 16; automatic three-seed aggregation after 43 | Seeds 29 and 43 separately authorized; seed-29 preflight 0 epochs `PASS`; seed 43 execution-blocked until 29 completes | `configs/yolov8_uav_phase11_p06_r256.json`; `scripts/run_yolov8_uav_phase11_p06_r256_later_seeds.py`; `tests/test_yolov8_uav_phase11_p06_r256.py` | 192.7345 projected minutes each, 385.469 total. Seed-29 preflight confirms 3,242 samples, 2,270/972 roles, model not loaded, zero epochs and zero Laura/M10-R160 contact. Seed-43 config and both paired controls validate, but the runner correctly refuses it before seed 29. Repetitions, seeds 59/71, other candidates and `KEEP` remain unauthorized |
| 2026-08-17 | Y8-UAV-P06-R256-THREE-SEED-v1 | Resolution-only R256 paired seed-29/43 completion and aggregate | Frozen 2,270 TRAIN / 972 VALIDATION population across five known UAS sources; paired B00 and R160 controls | Original polygon, zero margin, 256 px padded-bilinear input, zero augmentation, 30 epochs per seed and 570 checkpoint/threshold evaluations per run | Seeds 17, 29, 43 complete; seed 43 selected epoch 23/confidence 0.65 | `reports/yolov8_uav/Y8-UAV-P06-R256/three_seed_comparison.json`; `reports/yolov8_uav/Y8-UAV-P06-R256/seed43/summary.json`; `docs/preprocessing/yolov8_uav_phase11_p06_r256.md` | `NEEDS FULL DATA — STRONG IMPROVEMENT ELIGIBLE FOR FIVE-SEED CONFIRMATION` versus B00: equal-source macro F1 +0.05260, 5/5 mean-positive sources and 3/3 wins. Increment versus R160 is small/mixed: +0.00600, 2/3 wins, 3/5 sources, unstable dangerous-FN deltas (-20,+4,+2), coverage -0.00720 and Dice -0.00789. All checks pass; Laura 0/0; no `KEEP`, seed 59/71, repeat or next candidate authorized |
| 2026-08-17 | Y8-UAV-P06-RESOLUTION-CLOSURE-v1 | Owner closure of the YOLO P06 resolution-only decision | No new data or model reads; review of the paired B00/R160/R256 evidence | No computation; compare the three-seed R160 improvement over B00-96 with the incremental R256 result over R160 | Existing paired seeds 17, 29, 43 | `reports/yolov8_uav/Y8-UAV-P10/phase10_three_seed_screen.json`; `reports/yolov8_uav/Y8-UAV-P06-R256/three_seed_comparison.json`; `docs/preprocessing/yolov8_uav_phase11_p06_r256.md` | `CLOSED BY OWNER — SELECT R160 AS PROVISIONAL P06 RESOLUTION; DO NOT SELECT R256`. R160 improves equal-source macro F1 +0.04659 versus B00-96, wins 3/3 and is nonnegative in 5/5 sources. R256 retains `NEEDS FULL DATA — STRONG IMPROVEMENT ELIGIBLE FOR FIVE-SEED CONFIRMATION` versus B00, but its incremental +0.00600 versus R160 is mixed and does not justify replacement or extra cost. No `KEEP` or seeds 59/71. High-cost and unrun P06 rows remain blocked/deferred; full historical YOLO repetition cannot be claimed. At this 2026-08-17 closure the separate M10-R160 job was pending and untouched; it later closed without selection on 2026-08-21 as recorded above |
| 2026-08-17 | Y8-UAV-P07-DIRECT-EQUIVALENCE-v1 | P07 direct control closure | Frozen 2,270 TRAIN / 972 VALIDATION population across five known UAS sources | Exact reuse audit of direct crop-to-model B00-96 control; original polygon, 0% context, RGB/255, UAV-P01 and zero augmentation | Existing B00 seeds 17, 29, 43; zero new epochs | `outputs/local_context/yolov8_uav_phase11_p07_direct/equivalence_audit.json`; `docs/preprocessing/yolov8_uav_phase11_p07_direct.md` | `CLOSED_BY_EXACT_CONTROL_REUSE_NO_NEW_TREATMENT_EFFECT`. Manifest and three B00 result hashes match, all scientific checks pass, and Laura remains sealed with zero references/reads. This closes only the control row: P07 remains `PENDING`, R160 remains the provisional P06 input size, and GSD03 requires separate authorization |
| 2026-08-17 | Y8-UAV-P08-RGB255-EQUIVALENCE-v1 | P08 RGB/255 control closure | Frozen 2,270 TRAIN / 972 VALIDATION population across five known UAS sources | Exact reuse audit of the native Ultralytics B00-96 input scaling; RGB/255, original polygon, 0% context, UAV-P01 and zero augmentation | Existing B00 seeds 17, 29, 43; zero new epochs | `outputs/local_context/yolov8_uav_phase11_p08_rgb255/equivalence_audit.json`; `docs/preprocessing/yolov8_uav_phase11_p08_rgb255.md` | `CLOSED_BY_EXACT_CONTROL_REUSE_NO_NEW_TREATMENT_EFFECT`. Manifest, pinned Ultralytics source and three B00 result hashes match; the exact operation is float RGB divided by 255 with no ImageNet mean/std; all scientific checks pass and Laura remains sealed with zero references/reads. This closes only the control row: P08 remains `PENDING`, R160 remains the provisional P06 input size, and ImageNet normalization requires separate authorization |
| 2026-08-17 | Y8-UAV-P09-ATTENUATED-AUDIT-v2 | P09 attenuated-exterior individual no-training audit | All 3,242 frozen B00-96 development inputs; loader checks on 20 TRAIN and 20 VALIDATION cases | Exact frozen-label building geometry; alpha-valid exterior RGB x0.50 in both roles; building unchanged; invalid black | No model or epoch | `reports/yolov8_uav/Y8-UAV-P09-ATTENUATED/no_training_audit.json`; `reports/yolov8_uav/Y8-UAV-P09-ATTENUATED/loader_integration_audit.json`; `docs/preprocessing/yolov8_uav_phase11_p09_attenuated.md` | `PASS — NEEDS TIMING AUTHORIZATION`. 3,173/3,242 crops and 741/757 severe crops change; median exterior luminance ratio 0.50000; building RGB and loader targets remain exact. V2 removes a legacy resampled-polygon boundary mismatch. Laura 0/0; scientific decision `PENDING` |
| 2026-08-17 | Y8-UAV-P09-ATTENUATED-TIMING-v2 | P09 attenuated-exterior timing-only result | Frozen 2,270 TRAIN / 972 VALIDATION population across five sources | Exactly one CPU timing epoch; B00-96, exact-label exterior x0.50, batch 16, seed 17, zero random augmentation; metrics prohibited | One temporary timing epoch completed | `reports/yolov8_uav/Y8-UAV-P09-ATTENUATED/timing_epoch.json`; `docs/preprocessing/yolov8_uav_phase11_p09_attenuated.md` | `PASS — WITHIN TARGET`. Epoch including validation/checkpoint: 103.723 s; total wall: 148.463 s; 30-epoch projection: 51.8615 min. Metrics were not extracted/interpreted; all safety checks pass; Laura 0/0. Timing authorization consumed. Scientific seed 17, another seed/candidate and repeat remain unauthorized |
| 2026-08-17 | Y8-UAV-P09-ATTENUATED-SCIENTIFIC-AUTH-v2 | P09 scientific seed-17 authorization and preflight | Frozen 2,270 TRAIN / 972 VALIDATION population across five sources | Exactly one 30-epoch run; B00-96 control, exact-label exterior x0.50, batch 16, seed 17, CPU, AMP off and zero random augmentation | Authorized, not started; preflight 0 epochs `PASS` | `configs/yolov8_uav_phase11_p09_attenuated.json`; `scripts/run_yolov8_uav_phase11_p09_attenuated_scientific.py`; `docs/preprocessing/yolov8_uav_phase11_p09_attenuated.md` | Preflight confirms 3,242 inputs, exact roles/profile/hashes, model not loaded, 0 epochs and Laura 0/0. Scientific metrics are authorized. Another seed, repeat and another candidate remain prohibited; one seed cannot `KEEP` |
| 2026-08-18 | Y8-UAV-P09-ATTENUATED-SCIENTIFIC-v2 | P09 attenuated-exterior seed-17 scientific result and reporting recovery | Frozen 2,270 TRAIN / 972 VALIDATION population across five sources | Exact-label alpha-valid exterior RGB x0.50 in TRAIN/VALIDATION; 30 epochs; all 570 checkpoint/threshold pairs; B00 seed-17 control | Seed 17 completed; selected epoch 23 and confidence 0.65 | `reports/yolov8_uav/Y8-UAV-P09-ATTENUATED/summary.json`; `reports/yolov8_uav/Y8-UAV-P09-ATTENUATED/comparison_to_b00_seed17.json`; `reports/yolov8_uav/Y8-UAV-P09-ATTENUATED/scientific_attempt_01_failure.json`; `docs/preprocessing/yolov8_uav_phase11_p09_attenuated.md` | `NEEDS FULL DATA — INCONCLUSIVE`; equal-source macro F1 +0.01259 within B00 variability, pooled macro F1 +0.00108, 3/5 sources nonnegative, major precision +0.03876 but recall -0.09420 and F1 -0.03737, destroyed precision +0.00702, recall +0.08889 and F1 +0.04380, dangerous FN +5. Dice +0.03640, foreground mIoU +0.05990 and mask mAP50-95 +0.16869. A missing reporting-helper return caused a post-evaluation failure; reporting was recovered from complete artifacts with zero retraining, model loads or repeated inference. All checks pass; Laura 0/0. Owner closure is recorded in the following row |
| 2026-08-18 | Y8-UAV-P09-ATTENUATED-CLOSURE-v2 | P09 attenuated-exterior owner closure after precision/recall/F1 review | Completed seed-17 evidence and frozen reports | No new computation; owner review of aggregate classification, precision, recall, F1, severe-class safety, source heterogeneity and segmentation | No additional seed | `configs/yolov8_uav_phase11_p09_attenuated.json`; `docs/preprocessing/yolov8_uav_phase11_p09_attenuated.md`; `outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json` | `CLOSED — REJECT ATTENUATION, RETAIN B00`; formal one-seed result remains `NEEDS FULL DATA — INCONCLUSIVE`; attenuation is excluded from the pipeline; no later seed, repeat, next candidate or Laura access is authorized. This closes only the attenuated row, not the P09 family |
| 2026-08-18 | Y8-UAV-OVERNIGHT-R160-AUTH-v1 | Scoped unattended authorization for three independent R160 candidates | Frozen R160 development dataset: 2,270 TRAIN / 972 VALIDATION, five known UAS sources; frozen `Y8-UAV-R160` control reused without retraining | Mandatory order: A06 tempered class-source sampling `1/sqrt(class_count*source_count)`; A03 adaptive crop retaining at least 90% of visible building evidence; A05 coherent soft shadow at p=0.5, 10-25% building coverage and 0.70-0.85 transmission. All treatments TRAIN-only and mutually independent | Exactly one timing epoch plus one 30-epoch scientific run, seed 17, per candidate; unattended continuation; no later seeds | `configs/yolov8_uav_overnight_r160.json`; `scripts/run_yolov8_uav_overnight_r160.py`; `docs/preprocessing/yolov8_uav_overnight_r160.md` | `AUTHORIZED NOT STARTED — VERIFICATION SUBSET AND REAL LOADER PASS`. Miguel explicitly overrode the 240-minute projection stop for this block, so timing is informational and does not prevent the corresponding scientific run. No model or epoch was executed during preparation. Validation remains bit-exact to R160; UAV-P01 and the Laura seal remain intact. One seed cannot `KEEP`; repetitions, combinations and other candidates remain unauthorized |
| 2026-08-18 | Y8-UAV-A06-BALANCED-R160-v1 | Tempered class-source sampling scientific seed-17 result | Frozen R160 dataset: 2,270 TRAIN / 972 VALIDATION across five known UAS sources; direct frozen `Y8-UAV-R160` seed-17 control | TRAIN sampler weight `1/sqrt(class_count*source_count)`, replacement and 2,270 draws per epoch; image pixels and VALIDATION unchanged; 30 epochs and all 570 checkpoint/threshold evaluations | Seed 17; selected epoch 14 and confidence 0.60 | `reports/yolov8_uav/Y8-UAV-A06-BALANCED-R160/seed17/summary.json`; `reports/yolov8_uav/Y8-UAV-A06-BALANCED-R160/seed17/comparison_to_r160_seed17.json`; `docs/preprocessing/yolov8_uav_overnight_r160.md` | Automated runner label `NEEDS FULL DATA — LARGE DETERIORATION`; formal label `PENDING METHODOLOGY CONFLICT`. Equal-source macro F1 delta -0.03305, pooled macro F1 -0.01365, weighted F1 -0.01440 and balanced accuracy -0.00390. Major recall improves +0.14493 and dangerous false negatives fall 88 to 68, but 3/5 sources deteriorate, Ft Myers changes -0.16109, Dice -0.02613 and coverage -0.02160. The frozen registry would instead return `INCONCLUSIVE` because severe recall improves >=0.05 and dangerous FN decrease. Miguel must select the controlling rule; metrics are unaffected |
| 2026-08-18 | Y8-UAV-OVERNIGHT-R160-RECOVERY-v1 | Reporting failure recovery and unattended-run resume hardening | Completed A06 training/evaluation artifacts; completed 68,100-item A03 cache; no A03/A05 timing or training artifacts | Validate 17/17 A06 exit checks and exact full/sanitized summary agreement; create comparison only; add completed-evaluation and full-preflight/cache reuse | No new seed, model load, epoch or inference | `scripts/run_yolov8_uav_overnight_r160.py`; `outputs/local_context/yolov8_uav_overnight_r160/`; `docs/preprocessing/yolov8_uav_overnight_r160.md` | `PASS — READY TO RESUME`. The initial sequence stopped after successful A06 evaluation because the comparator received the complete internal summary instead of the sanitized schema (`KeyError: metrics_by_source`). Recovery performed zero model loads, zero epochs and zero repeated inference. The runner now normalizes fresh results, recovers completed evaluations, and reuses the validated preflight/A03 cache. A03 and A05 remain authorized but not started; Laura remains 0/0 |
| 2026-08-18 | Y8-UAV-A03-CROP90-R160-v1 | Adaptive crop90 R160 scientific seed-17 result | Same frozen R160 development population and seed-17 control | TRAIN-only adaptive source-window displacement retaining at least 90% of B00-visible building evidence; 160 px; 30 epochs and 570 evaluations | Seed 17; selected epoch 25/confidence 0.45 | `reports/yolov8_uav/Y8-UAV-A03-CROP90-R160/seed17/summary.json`; `reports/yolov8_uav/Y8-UAV-A03-CROP90-R160/seed17/comparison_to_r160_seed17.json` | `NEEDS FULL DATA — SEVERE-CLASS SAFEGUARD FAILED`; equal-source macro F1 -0.06246, only 1/5 sources nonnegative, destroyed recall -0.13333, destroyed F1 -0.22772, Dice -0.05986 and mask mAP50-95 -0.11586. Major recall improves +0.13768 and dangerous FN fall 88 to 71, but this does not compensate the destroyed-class and broad source/segmentation deterioration. Recommendation: `REJECT`, no later seeds; owner closure pending |
| 2026-08-18 | Y8-UAV-A05-SHADOW10-25-R160-v1 | Soft shadow R160 scientific seed-17 result | Same frozen R160 development population and seed-17 control | TRAIN-only coherent soft shadow p=0.5, 10-25% building coverage, transmission 0.70-0.85 and R160-scaled edge; 30 epochs and 570 evaluations | Seed 17; selected epoch 23/confidence 0.70 | `reports/yolov8_uav/Y8-UAV-A05-SHADOW10-25-R160/seed17/summary.json`; `reports/yolov8_uav/Y8-UAV-A05-SHADOW10-25-R160/seed17/comparison_to_r160_seed17.json` | `NEEDS FULL DATA — INCONCLUSIVE`; primary delta -0.01129 within B00 variability and 3/5 sources nonnegative. Pooled macro F1 +0.00158, weighted F1 +0.00381, balanced accuracy +0.00422, major recall +0.05072, destroyed recall +0.03333 and dangerous FN 88 to 78. Counterevidence: Ft Myers -0.08545, Dice -0.03354, coverage -0.03704 and missed-building rate +0.03704. Only balanced candidate worth owner review for paired seeds 29/43; not authorized and one seed cannot `KEEP` |
| 2026-08-18 | Y8-UAV-OVERNIGHT-R160-COMPLETE-v1 | Three-candidate seed-17 R160 screen completion | Frozen 2,270 TRAIN / 972 VALIDATION population; direct R160 seed-17 control | Three mutually independent TRAIN-only treatments; one timing plus one 30-epoch run each; all checkpoints and thresholds evaluated | Seed 17 only for each candidate | `reports/yolov8_uav/Y8-UAV-OVERNIGHT-R160/summary.json`; `docs/preprocessing/yolov8_uav_overnight_r160.md` | `PASS — OWNER REVIEW REQUIRED`. No candidate beats R160 on equal-source macro F1. A03 is recommended `REJECT`; A05 is the only balanced `INCONCLUSIVE` candidate potentially worth seeds 29/43; A06 has a formal rule conflict between the simplified runner label and frozen registry. Pipeline remains R160 without these augmentations. No later seeds, combinations or Laura access occurred or are authorized |
| 2026-08-18 | Y8-UAV-OVERNIGHT-R160-OWNER-CLOSURE-v1 | Owner review and closure of the three-candidate R160 screen | No new data, model load, epoch or inference; review of the completed seed-17 evidence | Preserve the frozen registry rule for A06; close A06 and A03 operationally; defer A05 without adding it to the pipeline | No additional seed | `configs/yolov8_uav_overnight_r160.json`; `docs/preprocessing/yolov8_uav_overnight_r160.md`; `outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json` | `OWNER REVIEW RECORDED`. A06 formal label `NEEDS FULL DATA — INCONCLUSIVE`, pipeline `REJECT`; A03 pipeline `REJECT`; A05 remains `NEEDS FULL DATA — INCONCLUSIVE/PENDING`. No seeds 29/43 are authorized now. Provisional R160 pipeline remains unchanged and Hurricane Laura remains sealed |
| 2026-08-21 | Y8-UAV-ADVISOR-AUGMENTATIONS-PREPARATION-v1 | No-training preparation of exactly three advisor candidates | Frozen R160 development population; parameter selection and visual/geometry audit use 2,270 TRAIN only; VALIDATION identity checked without parameter selection | Independent H/V flips p=0.5 each; fit-inside rotation p=0.5 and uniform ±3°; Gaussian noise p=0.5 with the single TRAIN-selected σ=2; all candidates independent | No model, timing epoch, scientific epoch, or seed result | `configs/yolov8_uav_advisor_augmentations.json`; `reports/yolov8_uav/Y8-UAV-ADVISOR-AUGMENTATIONS-v1/no_training_audit.json`; `reports/yolov8_uav/Y8-UAV-ADVISOR-AUGMENTATIONS-v1/loader_integration_audit.json`; `docs/preprocessing/yolov8_uav_advisor_augmentations.md` | `PASS — THREE CANDIDATES PREPARED; VISUAL APPROVED; FROZEN SPLIT RETAINED`. Geometry audited on all 2,270 TRAIN buildings: zero flip/rotation clipping and minimum rotation scale 0.951506. Noise σ=2 comes from TRAIN only; real loader alignment passes and VALIDATION is bit-exact to R160. Miguel approved the visual on 2026-08-21 and retained the exact historical split on 2026-08-22. No external access, model, epoch, metric or Laura read. All rows remain `PENDING`; every exact timing or scientific run still requires separate authorization |
| 2026-08-22 | Y8-UAV-A01-FLIPS-HV-R160-TIMING-v1 | Advisor-requested exact H/V flips timing-only result | Frozen R160 population: 2,270 TRAIN / 972 VALIDATION across five known sources; roles unchanged by Miguel's split decision | Exactly one CPU epoch; independent H/V flips p=0.5 each on TRAIN only; VALIDATION unaugmented; batch 16, seed 17; metrics prohibited | One temporary timing epoch completed | `configs/yolov8_uav_advisor_flips_timing.json`; `reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/timing_epoch.json`; `docs/preprocessing/yolov8_uav_advisor_augmentations.md` | `PASS — WITHIN TARGET`. Epoch including validation/checkpoint 98.878 s; total wall 115.830 s; 30-epoch projection 49.439 min. Exactly one epoch/checkpoint; model-quality metrics not extracted or interpreted; Laura 0/0. No scientific run, repeat, other seed, rotation, or noise candidate is authorized. Scientific decision remains `PENDING` |
| 2026-08-22 | Y8-UAV-A01-FLIPS-HV-R160-SCIENTIFIC-AUTH-v1 | Flips H/V scientific seed-17 authorization and zero-epoch preflight | Frozen R160 population: 2,270 TRAIN / 972 VALIDATION across five known sources; roles unchanged | Exactly one 30-epoch CPU run; independent H/V flips p=0.5 each on TRAIN only; VALIDATION clean; batch 16; evaluate 30 checkpoints and 570 checkpoint-threshold pairs against R160 | Seed 17 authorized, not started; preflight 0 epochs `PASS` | `configs/yolov8_uav_advisor_flips_scientific.json`; `scripts/run_yolov8_uav_advisor_flips_scientific.py`; `docs/preprocessing/yolov8_uav_advisor_augmentations.md` | `PREFLIGHT PASS — READY FOR MIGUEL'S ONE-SHOT TERMINAL COMMAND`. 3,242 inputs, model not loaded, zero scientific epochs and Laura 0/0. Scientific metrics may be viewed. One seed cannot `KEEP`; retry, later seed, rotation, Gaussian noise, another candidate and final-event access remain unauthorized |
| 2026-08-22 | Y8-UAV-A01-FLIPS-HV-R160-SCIENTIFIC-v1 | Advisor-requested exact H/V flips scientific seed-17 result | Frozen R160 population: 2,270 TRAIN / 972 VALIDATION across five known sources; unchanged within-source roles and paired R160 seed-17 control | Independent exact H/V flips p=0.5 each on TRAIN only; clean VALIDATION; 30 CPU epochs; all 30 checkpoints and 570 checkpoint-threshold pairs | Seed 17 complete; selected epoch 28 and confidence 0.60 | `reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/summary.json`; `reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/comparison_to_r160_seed17.json`; `docs/preprocessing/yolov8_uav_advisor_augmentations.md` | `NEEDS FULL DATA — INCONCLUSIVE`. Equal-source macro F1 +0.00349 within ±0.01943; 4/5 sources improve but Ft Myers -0.08568. Pooled macro/weighted F1/balanced accuracy +0.02982/+0.02200/+0.02627; all class F1 values improve; major/destroyed recall +0.10870/+0.01111; dangerous FN 88 → 73. Mask mAP50-95 +0.02956, but coverage -0.01646, Dice -0.01444, foreground mIoU -0.01279 and missed buildings 27 → 43. All checks pass; Laura 0/0. No `KEEP` or pipeline change; later seeds 29/43 and every other candidate remain unauthorized pending Miguel review |
| 2026-08-22 | Y8-UAV-A01-FLIPS-HV-R160-SEED29-AUTH-v1 | Flips H/V paired seed-29 authorization and zero-epoch preflight | Same frozen 2,270 TRAIN / 972 VALIDATION population; completed seed-17 evidence and paired R160 seed-29 control fixed by hash | Same TRAIN-only H/V treatment and 30-epoch/30-checkpoint/570-pair evaluation; only deterministic seed changes to 29 | Seed 29 authorized, not started; preflight `PASS` | `configs/yolov8_uav_advisor_flips_seed29_scientific.json`; `scripts/run_yolov8_uav_advisor_flips_scientific.py`; `docs/preprocessing/yolov8_uav_advisor_augmentations.md` | `PREFLIGHT PASS — READY FOR MIGUEL'S ONE-SHOT SEED-29 TERMINAL COMMAND`. All 3,242 inputs pass; model 0, epochs 0, Laura 0/0. Seed 43, retry, rotation, Gaussian noise, another candidate and final-event access remain unauthorized. No `KEEP` or pipeline change is possible from this authorization alone |
| 2026-08-23 | Y8-UAV-A01-FLIPS-HV-R160-SEED29-v1 | Flips H/V paired seed-29 result and two-seed interim review | Same frozen 2,270 TRAIN / 972 VALIDATION population; paired R160 controls for seeds 17/29 | Same TRAIN-only H/V treatment; seed 29 completes 30 epochs/checkpoints and 570 evaluations; descriptive interim aggregation with seed 17 | Seeds 17/29 complete; seed 29 selected epoch 24/confidence 0.45 | `reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/seed29/summary.json`; `reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/seed29/comparison_to_r160_seed29.json`; `reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/two_seed_interim_comparison.json`; `docs/preprocessing/yolov8_uav_advisor_augmentations.md` | Seed 29: `NEEDS FULL DATA — STRONG IMPROVEMENT`, primary +0.04243, balanced accuracy +0.03293, major/destroyed recall +0.05072/+0.02222, dangerous FN 74 → 64 and improved segmentation; counterevidence is 3/5 sources and destroyed precision/F1 -0.08373/-0.03757. Seeds 17/29 interim: `NEEDS FULL DATA — INCONCLUSIVE`, 2/2 paired wins, mean primary +0.02296, major recall +0.07971 and dangerous FN -12.5, but three-seed screen incomplete and source/destroyed precision stability unresolved. All checks pass; Laura 0/0; no `KEEP` or pipeline change. Seed 43 requires separate authorization |
| 2026-08-23 | Y8-UAV-A01-FLIPS-HV-R160-SEED43-AUTH-v1 | Final paired flips H/V screen seed-43 authorization and zero-epoch preflight | Same frozen 2,270 TRAIN / 972 VALIDATION population; completed seed-17/29 evidence, two-seed interim report and paired R160 seed-43 control fixed by hash | Same TRAIN-only H/V treatment; exactly one 30-epoch seed-43 run followed by 30-checkpoint/570-pair evaluation; only the deterministic seed changes | Seed 43 authorized, not started; preflight `PASS` | `configs/yolov8_uav_advisor_flips_seed43_scientific.json`; `scripts/run_yolov8_uav_advisor_flips_scientific.py`; `tests/test_yolov8_uav_advisor_augmentations.py`; `docs/preprocessing/yolov8_uav_advisor_augmentations.md` | `PREFLIGHT PASS — READY FOR MIGUEL'S ONE-SHOT SEED-43 TERMINAL COMMAND`. All 3,242 inputs pass; model 0, epochs 0, Laura 0/0. Retry, seeds 59/71, rotation, Gaussian noise, another candidate and final-event access remain unauthorized. No `KEEP` or pipeline change follows from authorization or preflight |
| 2026-08-23 | Y8-UAV-A01-FLIPS-HV-R160-THREE-SEED-v1 | Seed-43 result and complete paired flips H/V three-seed screen | Same frozen 2,270 TRAIN / 972 VALIDATION population across five known sources; paired R160 controls for seeds 17/29/43 | Independent exact H/V flips p=0.5 each on TRAIN only; clean VALIDATION; 30 epochs/checkpoints and 570 evaluations per seed | Seeds 17/29/43 complete; selected epoch/confidence 28/0.60, 24/0.45 and 27/0.65 | `reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/seed43/summary.json`; `reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/seed43/comparison_to_r160_seed43.json`; `reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/three_seed_comparison.json`; `docs/preprocessing/yolov8_uav_advisor_augmentations.md` | Seed 43: `NEEDS FULL DATA — STRONG IMPROVEMENT`, primary +0.02244, 5/5 sources positive, major/destroyed recall +0.00725/+0.02222 and dangerous FN 76 → 71, but coverage -0.06790 and missed buildings 20 → 86. Three-seed decision: `NEEDS FULL DATA — STRONG IMPROVEMENT ELIGIBLE FOR FIVE-SEED CONFIRMATION`; primary mean +0.02278 above +0.01943, 3/3 wins, 4/5 mean-positive sources, major/destroyed recall +0.05556/+0.01852 and dangerous FN -10.0. Counterevidence: Idalia +0.09583 drives most of the gain; excluding it sources average +0.00452; coverage/Dice/foreground mIoU -0.02126/-0.02020/-0.01934 despite mask mAP50-95 +0.02278. All checks pass; Laura 0/0. Not `KEEP`; no pipeline change, seeds 59/71, retry, rotation, noise or other candidate authorized pending Miguel review |
| 2026-08-23 | Y8-UAV-A01-ROT3-R160-TIMING-PREP-v1 | Small fit-inside rotation activation and zero-epoch timing preflight | Same frozen R160 population: 2,270 TRAIN / 972 VALIDATION across five known sources; exact paired R160 control retained | Probability 0.5, continuous uniform angle -3 to +3 degrees on TRAIN only; rotate RGB/alpha/polygon together; fit complete canvas inside R160; VALIDATION clean; one possible timing epoch remains unauthorized | No model, epoch, candidate metric, or new seed | `configs/yolov8_uav_advisor_rot3_timing.json`; `scripts/run_yolov8_uav_advisor_rot3_timing.py`; `tests/test_yolov8_uav_advisor_augmentations.py`; `docs/preprocessing/yolov8_uav_advisor_augmentations.md` | `PASS — TIMING PREPARED, WAITING EXACT OWNER AUTHORIZATION`. Miguel deferred the optional five-seed flips confirmation without rejecting it and made ROT3 the only active candidate. The preflight passes all 3,242 cases with model 0, epochs 0, Laura 0/0 and no split rebuild. Reused exact evidence shows zero clipped TRAIN polygons, including severe classes, minimum linear scale 0.951506, approved visuals, real-loader alignment and bit-exact R160 VALIDATION. Timing metrics remain prohibited; timing, science, retry, another seed/candidate and final-event access are not authorized |
| 2026-08-23 | Y8-UAV-A01-ROT3-R160-TIMING-v1 | Small fit-inside rotation timing-only result | Same frozen R160 population: 2,270 TRAIN / 972 VALIDATION across five known sources; exact roles retained | Exactly one CPU epoch; probability-0.5 uniform rotation from -3 to +3 degrees on TRAIN only; full canvas fit inside R160; clean VALIDATION; batch 16, seed 17; metrics prohibited | One temporary timing epoch completed | `configs/yolov8_uav_advisor_rot3_timing.json`; `reports/yolov8_uav/Y8-UAV-A01-ROT3-R160/timing_epoch.json`; `docs/preprocessing/yolov8_uav_advisor_augmentations.md` | `PASS — WITHIN TARGET`. Epoch including validation/checkpoint: 97.7429 s; total wall: 114.6065 s; 30-epoch projection: 48.87145 min. Exactly one epoch/checkpoint; metrics were not extracted, interpreted, compared, or used. All safety checks pass; no science, retry, other seed/candidate, or split remap occurred; Laura 0/0. Timing authorization consumed. Exactly one 30-epoch seed-17 scientific run requires separate authorization; scientific decision remains `PENDING` and R160 stays unchanged |
| 2026-08-23 | Y8-UAV-A01-ROT3-R160-SCIENTIFIC-AUTH-v1 | Small fit-inside rotation scientific seed-17 authorization and zero-epoch preflight | Same frozen R160 population: 2,270 TRAIN / 972 VALIDATION across five known sources; paired R160 seed-17 control fixed by hash | Exactly one 30-epoch CPU run; probability-0.5 uniform rotation from -3 to +3 degrees on TRAIN only; full canvas fit inside R160; clean VALIDATION; batch 16, seed 17; evaluate all 30 checkpoints and 570 checkpoint-threshold pairs | Seed 17 authorized, not started; preflight `PASS` | `configs/yolov8_uav_advisor_rot3_scientific.json`; `scripts/run_yolov8_uav_advisor_rot3_scientific.py`; `tests/test_yolov8_uav_advisor_augmentations.py`; `docs/preprocessing/yolov8_uav_advisor_augmentations.md` | `PREFLIGHT PASS — READY FOR MIGUEL'S ONE-SHOT TERMINAL COMMAND`. All 3,242 inputs pass; model 0, epochs 0, Laura 0/0. Authorization will be consumed immediately before model loading. One seed cannot `KEEP`; retry, another seed, flips confirmation, Gaussian noise, another candidate, split remap and final-event access remain unauthorized |
| 2026-08-23 | Y8-UAV-A01-ROT3-R160-SCIENTIFIC-v1 | Small fit-inside rotation scientific seed-17 result | Same frozen R160 population: 2,270 TRAIN / 972 VALIDATION across five known sources; exact paired R160 seed-17 control; Laura 0 references / 0 source reads | Exactly one 30-epoch CPU run; probability-0.5 uniform rotation from -3 to +3 degrees on TRAIN only; full canvas fit inside R160; clean VALIDATION; batch 16, seed 17; all 30 checkpoints and 570 checkpoint-threshold pairs evaluated | Selected epoch 30 / confidence 0.55; 30/30 epochs and checkpoints; 50.58866 training wall minutes | `reports/yolov8_uav/Y8-UAV-A01-ROT3-R160/summary.json`; `reports/yolov8_uav/Y8-UAV-A01-ROT3-R160/comparison_to_r160_seed17.json`; `docs/preprocessing/yolov8_uav_advisor_augmentations.md` | `PASS — NEEDS FULL DATA — INCONCLUSIVE`. Equal-source macro F1 0.53751, delta -0.01782: 2/5 sources improve, 3 decline, including Ft Myers -0.09110 and Idalia -0.04115; the result sits only 0.00161 above the registered large-deterioration boundary. Pooled macro F1 +0.02349, balanced accuracy +0.04037, major/destroyed recall +0.13768/+0.02222, dangerous FN 88 → 68, coverage +0.01235, Dice +0.01396 and mask mAP50-95 +0.02065. Mixed evidence from one within-known-source seed cannot `KEEP`; retain R160 without ROT3. Scientific authorization consumed. No repeat, later seed, other candidate, split remap or final-event access authorized; Miguel reviews before any continuation |
| 2026-08-24 | Y8-UAV-A01-ROT3-R160-SEEDS29-43-AUTH-v1 | Paired ROT3 seed-29/43 authorization and seed-29 zero-epoch preflight | Same frozen 2,270 TRAIN / 972 VALIDATION population across five known sources; completed seed-17 evidence and paired R160 controls for seeds 29/43 fixed by hash | Same TRAIN-only probability-0.5 uniform rotation ±3° with complete-canvas fit inside R160; CPU, batch 16, 30 epochs/checkpoints and 570 checkpoint-threshold pairs per seed; mandatory order 29 then 43 | Seeds 29/43 authorized; seed 29 not started and preflight `PASS`; seed 43 blocked until seed-29 `PASS` | `configs/yolov8_uav_advisor_rot3_later_seeds.json`; `scripts/run_yolov8_uav_advisor_rot3_later_seeds.py`; `tests/test_yolov8_uav_advisor_augmentations.py`; `docs/preprocessing/yolov8_uav_advisor_augmentations.md` | `PREFLIGHT PASS — SEED 29 READY, SEED 43 ORDER-BLOCKED`. Preflight confirms 3,242 inputs, 2,270/972 roles, model 0, epochs 0, Laura 0/0 and unchanged profile/control. Each seed is one-shot; failure prohibits rerun and keeps the next seed blocked. After seed 43 the runner aggregates seeds 17/29/43. Three seeds cannot `KEEP`; seeds 59/71, another candidate, repeat, split remap and final-event access remain unauthorized |
| 2026-08-24 | Y8-UAV-A01-ROT3-R160-SEED29-v1 | Paired ROT3 seed-29 scientific result | Same frozen 2,270 TRAIN / 972 VALIDATION population; exact paired R160 seed-29 control; Laura 0/0 | Same TRAIN-only ROT3 treatment; 30 epochs/checkpoints and 570 checkpoint-threshold evaluations | Seed 29 complete; selected epoch 15 / confidence 0.65 | `reports/yolov8_uav/Y8-UAV-A01-ROT3-R160/seed29/summary.json`; `reports/yolov8_uav/Y8-UAV-A01-ROT3-R160/seed29/comparison_to_r160_seed29.json` | `PASS — NEEDS FULL DATA — SEVERE-CLASS SAFEGUARD FAILED`. Equal-source macro F1 +0.01513 remains below the +0.01943 strong boundary. Major/destroyed recall change −0.04348/−0.05556, so destroyed exceeds the registered −0.05 safety limit; dangerous false negatives rise 74 → 92. No `KEEP`; seed-43 execution remained permitted because the scientific run itself returned `PASS` and the paired stability screen was already authorized |
| 2026-08-24 | Y8-UAV-A01-ROT3-R160-THREE-SEED-v1 | Seed-43 result, aggregation-only recovery, and complete paired ROT3 three-seed screen | Same frozen 2,270 TRAIN / 972 VALIDATION population across five known sources; paired R160 controls for seeds 17/29/43; Laura 0/0 | Same TRAIN-only ROT3 treatment; 30 epochs/checkpoints and 570 evaluations per seed; registered three-seed mean and source/severe-class guardrails | Seeds 17/29/43 complete; seed 43 selected epoch 28 / confidence 0.70 | `reports/yolov8_uav/Y8-UAV-A01-ROT3-R160/seed43/summary.json`; `reports/yolov8_uav/Y8-UAV-A01-ROT3-R160/seed43/comparison_to_r160_seed43.json`; `reports/yolov8_uav/Y8-UAV-A01-ROT3-R160/three_seed_comparison.json`; `scripts/run_yolov8_uav_advisor_rot3_later_seeds.py` | Seed 43 completed all science and returned `NEEDS FULL DATA — INCONCLUSIVE`: primary +0.00059, major/destroyed recall −0.03623/+0.01111 and dangerous FN 76 → 83. Initial aggregation then failed on `KeyError: 'delta'`; the recovery reused the existing 30 epochs/checkpoints and 570 evaluations, loaded no model and started zero epochs. Three-seed decision: `NEEDS FULL DATA — INCONCLUSIVE`; primary mean −0.00070, 2/3 wins but only 1/5 mean-positive sources, major/destroyed recall +0.01932/−0.00741, dangerous FN +1.67, pooled macro F1 +0.01117, balanced accuracy −0.00200, coverage/Dice/foreground mIoU −0.02160/−0.02138/−0.02131 and mask mAP50-95 +0.00369. All checks pass; no `KEEP`, seeds 59/71, repeat, other candidate, split remap or final-event access authorized |
| 2026-08-24 | Y8-UAV-A07-GAUSSIAN-R160-TIMING-PREP-v1 | Gaussian-noise activation and zero-epoch timing preflight | Frozen R160 population: 2,270 TRAIN / 972 VALIDATION across five known sources; exact paired R160 control retained | TRAIN-only p=0.5 independent zero-mean RGB Gaussian noise, one TRAIN-selected σ=2/255 level, alpha-valid RGB only; VALIDATION clean; one possible timing epoch remains unauthorized | No model, epoch, candidate metric, or new seed | `configs/yolov8_uav_advisor_gaussian_timing.json`; `scripts/run_yolov8_uav_advisor_gaussian_timing.py`; `tests/test_yolov8_uav_advisor_augmentations.py`; `docs/preprocessing/yolov8_uav_advisor_augmentations.md` | `PASS — TIMING PREPARED, WAITING EXACT OWNER AUTHORIZATION`. Miguel closed active ROT3 review without more seeds and made Gaussian the only active candidate. The preflight passes all 3,242 cases with model 0, epochs 0, Laura 0/0 and no split rebuild. Timing metrics remain prohibited; timing, science, retry, another seed/candidate and final-event access are not authorized |
| 2026-08-24 | Y8-UAV-A07-GAUSSIAN-R160-TIMING-v1 | Gaussian-noise timing-only result | Same frozen R160 population: 2,270 TRAIN / 972 VALIDATION across five known sources; exact roles retained | Exactly one CPU epoch; TRAIN-only p=0.5 independent zero-mean Gaussian RGB noise at σ=2/255 on alpha-valid pixels; clean VALIDATION; batch 16, seed 17; quality metrics prohibited | One temporary timing epoch completed | `configs/yolov8_uav_advisor_gaussian_timing.json`; `reports/yolov8_uav/Y8-UAV-A07-GAUSSIAN-R160/timing_epoch.json`; `docs/preprocessing/yolov8_uav_advisor_augmentations.md` | `PASS — WITHIN TARGET`. Epoch including validation/checkpoint: 96.822 s; total wall: 114.246338 s; 30-epoch projection: 48.411 min. Exactly one epoch/checkpoint; metrics were not extracted, interpreted, compared, or used. All safety checks pass; no science, retry, other seed/candidate, or split remap occurred; Laura 0/0. Timing authorization consumed. Exactly one 30-epoch seed-17 scientific run requires separate authorization; scientific decision remains `PENDING` and R160 stays unchanged |
| 2026-08-24 | Y8-UAV-A07-GAUSSIAN-R160-SCIENTIFIC-AUTH-v1 | Gaussian-noise scientific seed-17 authorization and zero-epoch preflight | Same frozen 2,270 TRAIN / 972 VALIDATION population; completed Gaussian timing evidence and paired R160 seed-17 control fixed by hash | Exactly one 30-epoch CPU run; TRAIN-only p=0.5 independent zero-mean Gaussian RGB noise at σ=2/255 on alpha-valid pixels; clean VALIDATION; batch 16, seed 17; evaluate all 30 checkpoints and 570 checkpoint-threshold pairs | Seed 17 authorized, not started; preflight `PASS` | `configs/yolov8_uav_advisor_gaussian_scientific.json`; `scripts/run_yolov8_uav_advisor_gaussian_scientific.py`; `tests/test_yolov8_uav_advisor_augmentations.py`; `docs/preprocessing/yolov8_uav_advisor_augmentations.md` | `PREFLIGHT PASS — READY FOR MIGUEL'S ONE-SHOT TERMINAL COMMAND`. All 3,242 inputs pass; model 0, epochs 0, Laura 0/0. Authorization will be consumed immediately before model loading. One seed cannot `KEEP`; retry, another seed/candidate, split remap and final-event access remain unauthorized |
| 2026-08-24 | Y8-UAV-A07-GAUSSIAN-R160-SCIENTIFIC-v1 | Gaussian-noise scientific seed-17 result | Same frozen 2,270 TRAIN / 972 VALIDATION population across five known sources; exact paired R160 seed-17 control; Laura 0 references / 0 source reads | Exactly one 30-epoch CPU run; TRAIN-only p=0.5 independent zero-mean Gaussian RGB noise at σ=2/255 on alpha-valid pixels; clean VALIDATION; batch 16, seed 17; all 30 checkpoints and 570 checkpoint-threshold pairs evaluated | Selected epoch 27 / confidence 0.65; 30/30 epochs and checkpoints; 47.34025 training wall minutes | `reports/yolov8_uav/Y8-UAV-A07-GAUSSIAN-R160/summary.json`; `reports/yolov8_uav/Y8-UAV-A07-GAUSSIAN-R160/comparison_to_r160_seed17.json`; `docs/preprocessing/yolov8_uav_advisor_augmentations.md` | `PASS — NEEDS FULL DATA — LARGE DETERIORATION`. Equal-source macro F1 0.53197, delta −0.02336 beyond the registered −0.01943 deterioration boundary; 4/5 sources decline, including Ft Myers −0.08455 and Kennedy −0.05370. Counterevidence: pooled macro/weighted F1 and balanced accuracy improve +0.00797/+0.01087/+0.01147; major recall +0.01449, destroyed recall −0.01111, dangerous FN 88 → 87, so the severe-class guardrail passes; coverage/Dice/foreground mIoU improve +0.00617/+0.00724/+0.00792. One seed cannot `KEEP`; no automatic `REJECT` while the registered severe/segmentation counterevidence remains. Retain R160 without Gaussian pending Miguel review. Authorization consumed; no retry, later seed, other candidate, split remap or Laura access authorized |
| 2026-08-30 | Y8-UAV-A07-GAUSSIAN-R160-CLOSURE-v1 | Gaussian owner closure | Reuses the completed seed-17 timing/scientific evidence; no new data or computation | Preserve formal result; apply owner pipeline decision only | Existing seed 17; no later Gaussian seed | `reports/yolov8_uav/Y8-UAV-A07-GAUSSIAN-R160/comparison_to_r160_seed17.json`; `docs/preprocessing/yolov8_uav_advisor_augmentations.md` | Formal `NEEDS FULL DATA — LARGE DETERIORATION`; operational `REJECT`. Exclude Gaussian noise, retain R160 without noise, and authorize no Gaussian continuation. Zero new model, epoch, inference, split change, or Laura access |
| 2026-08-30 | Y8-UAV-R160-FLIPS-FIVE-SEED-CONFIRMATION-PREP-v1 | R160 and flips seed-59/71 confirmation preparation | Frozen 3,242-case population, 2,270 TRAIN / 972 VALIDATION; existing seeds 17/29/43 fixed by hash | Future paired order B00→R160→R160+flips for seed 59, then seed 71; 30 epochs and 570 evaluations per run only if separately authorized | Seeds 59/71 prepared; no run authorized or started | `configs/yolov8_uav_r160_flips_five_seed_confirmation.json`; `scripts/prepare_yolov8_uav_r160_flips_five_seed_confirmation.py`; `docs/preprocessing/yolov8_uav_r160_flips_five_seed_confirmation.md` | `PASS — PREPARED WITHOUT TRAINING`. Six configurations pass over 3,242 inputs each; models 0, epochs 0, candidate metrics 0, Laura 0/0, future destinations empty. B00 is required as the paired R160 control. Execution requires separate authorization |
| 2026-08-30 | Y8-UAV-R160-CONFIRMATION-TIMING-SEED59-v1 | Metric-blind R160 seed-59 timing-only result for phase-12 planning | Same frozen 3,242-case population, 2,270 TRAIN / 972 VALIDATION; exact split and R160 profile retained | Exactly one CPU epoch at 160 px, batch 16, seed 59 and zero augmentation; quality metrics prohibited | One temporary timing epoch completed; none of the six scientific runs started | `configs/yolov8_uav_r160_confirmation_timing.json`; `scripts/run_yolov8_uav_r160_confirmation_timing.py`; `reports/yolov8_uav/Y8-UAV-R160/timing_seed59_epoch.json`; `docs/preprocessing/yolov8_uav_r160_flips_five_seed_confirmation.md` | `PASS — WITHIN TARGET`. Epoch including validation/checkpoint: 95.854 s; total wall: 127.493 s; R160 30-epoch training projection: 47.927 min. Planning estimate for the six scientific trainings: 304.430 min (about 5 h 4 min), combining the new R160 timing with historical B00/flips means; checkpoint evaluation remains additional. Exactly one epoch/checkpoint; metrics were not extracted, interpreted, compared or used. All safety checks pass; split unchanged, Laura 0/0, timing permission consumed, scientific runs 0/6. Separate owner authorization is still required for the exact six-run sequence |
| 2026-08-30 | Y8-UAV-B00-SEED59-SCIENTIFIC-AUTH-v1 | B00 seed-59 paired-control scientific authorization and zero-epoch preflight | Same frozen 3,242-case population, 2,270 TRAIN / 972 VALIDATION across five known sources; B00 96 px dataset and roles fixed by hash | Exactly one 30-epoch CPU run, seed 59, batch 16, AMP off, deterministic, zero augmentation, 30 checkpoints and 570 registered checkpoint-threshold evaluations | B00 seed 59 authorized, not started; all other confirmation runs unauthorized | `configs/yolov8_uav_b00_seed59_scientific.json`; `scripts/run_yolov8_uav_b00_seed59_scientific.py`; `tests/test_yolov8_uav_b00_seed59_scientific.py`; `docs/preprocessing/yolov8_uav_r160_flips_five_seed_confirmation.md` | `PREFLIGHT PASS — READY FOR MIGUEL'S ONE-SHOT TERMINAL COMMAND`. All 3,242 inputs pass with model 0, epochs 0, zero augmentation and Laura 0/0. Planning estimate: 58.21 training minutes plus 10.64 minutes for a fresh 30-checkpoint evaluation, about 68.86 minutes total. A broader six-run authorization record was superseded before execution to honor Miguel's exact narrower scope. Permission is consumed immediately before model loading. B00 is a reference and yields no individual pipeline decision; R160 seed 59, flips, seed 71, retry, split remap and final-event access require separate authorization |
| 2026-08-30 | Y8-UAV-B00-SEED59-SCIENTIFIC-v1 | B00 seed-59 paired-control scientific result | Same frozen 3,242-case population, 2,270 TRAIN / 972 VALIDATION across five known sources; B00 96 px dataset and roles fixed by hash | Exactly one 30-epoch CPU run, seed 59, batch 16, AMP off, deterministic, zero augmentation, all 30 checkpoints and all 570 checkpoint-threshold evaluations | Seed 59 complete; epoch 23 and confidence 0.65 selected by the registered rule | `reports/yolov8_uav/Y8-UAV-B00/seed59/summary.json`; `reports/yolov8_uav/Y8-UAV-B00/seed59/handoff.json`; `configs/yolov8_uav_b00_seed59_scientific.json`; `docs/preprocessing/yolov8_uav_r160_flips_five_seed_confirmation.md` | `PASS — PAIRED REFERENCE ONLY; NO INDIVIDUAL PIPELINE DECISION`. Macro F1 0.61457, weighted F1 0.63098, balanced accuracy 0.62196, combined major/destroyed recall 0.68860 and 71 dangerous false negatives. Major-damage recall/F1 are 0.48551/0.47518; destroyed recall/F1 are 0.78889/0.75132. Training took 25.9095 min and fresh checkpoint-grid inference 5.1930 min. All 16 scientific checks pass, population and roles are unchanged, zero augmentation, Laura 0/0. The one-shot authorization is consumed and repeat is blocked. R160 seed 59, flips seed 59 and all seed-71 runs remain unrun and unauthorized; Miguel must review B00 before any separate R160 authorization |
| 2026-08-30 | Y8-UAV-R160-SEED59-SCIENTIFIC-AUTH-v1 | R160 seed-59 scientific authorization and zero-epoch preflight | Same frozen 3,242-case population, 2,270 TRAIN / 972 VALIDATION across five known sources; R160 160 px dataset and roles fixed by hash; completed B00 seed-59 control fixed by summary hash | Exactly one 30-epoch CPU run, seed 59, batch 16, AMP off, deterministic, zero augmentation, all 30 checkpoints and all 570 checkpoint-threshold evaluations against B00 seed 59 | R160 seed 59 authorized, not started; B00 complete; all later confirmation runs unauthorized | `configs/yolov8_uav_r160_seed59_scientific.json`; `scripts/run_yolov8_uav_r160_seed59_scientific.py`; `tests/test_yolov8_uav_r160_seed59_scientific.py`; `docs/preprocessing/yolov8_uav_r160_flips_five_seed_confirmation.md` | `PREFLIGHT PASS — READY FOR MIGUEL'S ONE-SHOT TERMINAL COMMAND`. All 3,242 inputs pass with model 0, epochs 0, zero augmentation and Laura 0/0. B00 seed 59 is complete and hash-verified. Timing projects 47.927 training minutes; fresh R160 checkpoint-grid evaluation averaged 17.731 minutes at seeds 29/43, for about 65.658 minutes total. Permission is consumed immediately before model loading. This fourth R160 seed cannot decide the five-seed confirmation alone. Flips seed 59, seed 71, retry, split remap and final-event access remain unauthorized |
| 2026-08-31 | Y8-UAV-R160-SEED59-SCIENTIFIC-v1 | R160 seed-59 paired scientific result | Same frozen 3,242-case population, 2,270 TRAIN / 972 VALIDATION across five known sources; R160 160 px dataset and completed B00 seed-59 control fixed by hash | Exactly one 30-epoch CPU run, seed 59, batch 16, AMP off, deterministic, zero augmentation, all 30 checkpoints and all 570 checkpoint-threshold evaluations | Seed 59 complete; epoch 26 and confidence 0.60 selected by the registered rule | `reports/yolov8_uav/Y8-UAV-R160/seed59/summary.json`; `reports/yolov8_uav/Y8-UAV-R160/seed59/comparison_to_b00_seed59.json`; `reports/yolov8_uav/Y8-UAV-R160/seed59/handoff.json`; `configs/yolov8_uav_r160_seed59_scientific.json`; `docs/preprocessing/yolov8_uav_r160_flips_five_seed_confirmation.md` | `PASS — FIVE-SEED R160 DECISION PENDING`. Versus B00 seed 59: equal-source macro F1 +0.06912 with 5/5 source deltas positive; pooled macro F1 +0.03991, weighted F1 +0.03914 and balanced accuracy +0.03691. Major/destroyed recall changes +0.07971/+0.01111 and dangerous false negatives fall 71 → 58. Counter-signals: minor-damage recall -0.00692, coverage -0.01132, Dice -0.00684 and foreground mean IoU -0.00344; mask mAP50-95 +0.00360. Training took 45.9478 min and fresh grid evaluation 9.2700 min. All 16 checks pass, roles and population are unchanged, zero augmentation, Laura 0/0. This is the fourth R160 seed, not `KEEP`; seed 71 and the required sequence remain pending. Permission is consumed; flips seed 59, seed 71 and retry remain unrun and unauthorized |
| 2026-08-31 | Y8-UAV-FLIPS-SEED59-SCIENTIFIC-AUTH-v1 | R160+flips H/V seed-59 scientific authorization and zero-epoch preflight | Same frozen 3,242-case population, 2,270 TRAIN / 972 VALIDATION across five known sources; R160 160 px dataset and completed R160 seed-59 control fixed by hash | Exactly one 30-epoch CPU run, seed 59, batch 16, AMP off and deterministic; independent exact H/V reflections with probability 0.5 per axis in TRAIN only; VALIDATION clean; all 30 checkpoints and 570 evaluations | Flips seed 59 authorized, not started; B00/R160 seed 59 complete; seed 71 and all later runs unauthorized | `configs/yolov8_uav_flips_seed59_scientific.json`; `scripts/run_yolov8_uav_flips_seed59_scientific.py`; `tests/test_yolov8_uav_flips_seed59_scientific.py`; `docs/preprocessing/yolov8_uav_r160_flips_five_seed_confirmation.md` | `PREFLIGHT PASS — READY FOR MIGUEL'S ONE-SHOT TERMINAL COMMAND`. All 3,242 inputs pass with model 0, epochs 0 and Laura 0/0. The completed R160 seed-59 control and preparation are hash-verified. Historical seeds 17/29/43 project 46.075 training minutes plus 9.316 minutes for fresh checkpoint evaluation, about 55.391 minutes total. Permission is consumed immediately before model loading; a failure does not authorize retry. This fourth flips seed cannot produce `KEEP` before seed 71. B00/R160 reruns, seed 71, split remap, another candidate and final-event access remain unauthorized |
| 2026-08-31 | Y8-UAV-FLIPS-SEED59-SCIENTIFIC-v1 | R160+flips H/V seed-59 paired scientific result and four-seed interim | Same frozen 3,242-case population, 2,270 TRAIN / 972 VALIDATION across five known sources; completed paired R160 seed-59 control | Exactly one 30-epoch CPU run with independent exact H/V flips p=0.5 per axis in TRAIN only, clean VALIDATION, 30 checkpoints and 570 checkpoint-threshold evaluations | Seed 59 complete; epoch 30 and confidence 0.50 selected; four completed flips seeds 17/29/43/59 | `reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/seed59/summary.json`; `reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/seed59/comparison_to_r160_seed59.json`; `reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/four_seed_interim.json`; `configs/yolov8_uav_flips_seed59_scientific.json` | `PASS — FIVE-SEED DECISION PENDING`. Seed 59 versus R160: equal-source macro F1 +0.00741, pooled macro F1 +0.00615, weighted F1 -0.00173 and balanced accuracy -0.00230; 3/5 sources improve. Segmentation improves strongly: coverage +0.03704, Dice +0.03475, foreground mean IoU +0.03298 and mask mAP50-95 +0.02103. Safety counter-signal: major recall -0.09420 and dangerous false negatives +18, while destroyed recall is unchanged. Four-seed interim: primary mean +0.01894 with 4/4 wins, mean major/destroyed recall +0.01812/+0.01389 and dangerous FN -3.0, but two mean source deltas remain slightly negative and the source/seed signal is unstable. The registered rule requires exactly five seeds, so no `KEEP/REJECT` is assigned. Permission consumed; seed 71, retry and Laura remain unauthorized |
| 2026-08-31 | Y8-UAV-B00-SEED71-SCIENTIFIC-AUTH-v1 | B00 seed-71 paired-control scientific authorization and zero-epoch preflight | Same frozen 3,242-case population, 2,270 TRAIN / 972 VALIDATION across five known sources; B00 96 px dataset; all three seed-59 runs fixed by config/report hashes | Exactly one 30-epoch CPU run, seed 71, batch 16, AMP off, deterministic, zero augmentation, 30 checkpoints and 570 registered checkpoint-threshold evaluations | B00 seed 71 authorized, not started; 3/6 prepared future runs complete; R160/flips seed 71 unauthorized | `configs/yolov8_uav_b00_seed71_scientific.json`; `scripts/run_yolov8_uav_b00_seed71_scientific.py`; `tests/test_yolov8_uav_b00_seed71_scientific.py`; `docs/preprocessing/yolov8_uav_r160_flips_five_seed_confirmation.md` | `PREFLIGHT PASS — READY FOR MIGUEL'S ONE-SHOT TERMINAL COMMAND`. All 3,242 inputs pass with 2,270/972 roles, model 0, epochs 0, zero augmentation and Laura 0/0. The nine required seed-59 authorization/summary/handoff artifacts are hash-verified. Planning estimate remains 58.21 training minutes plus 10.64 minutes for fresh checkpoint evaluation, about 68.86 minutes total. Permission is consumed immediately before the first model load; failure does not authorize retry. B00 is a paired reference and cannot decide the pipeline alone. R160 seed 71, flips seed 71, another seed/candidate, split remap, external service and final-event access remain unauthorized |
| 2026-08-31 | Y8-UAV-B00-SEED71-SCIENTIFIC-v1 | B00 seed-71 paired-control scientific result | Same frozen 3,242-case population, 2,270 TRAIN / 972 VALIDATION across five known sources; B00 96 px dataset and roles fixed by hash | Exactly one 30-epoch CPU run, seed 71, batch 16, AMP off, deterministic, zero augmentation, all 30 checkpoints and all 570 checkpoint-threshold evaluations | Seed 71 complete; epoch 28 and confidence 0.65 selected by the registered rule; 4/6 prepared future runs complete | `reports/yolov8_uav/Y8-UAV-B00/seed71/summary.json`; `reports/yolov8_uav/Y8-UAV-B00/seed71/handoff.json`; `configs/yolov8_uav_b00_seed71_scientific.json`; `docs/preprocessing/yolov8_uav_r160_flips_five_seed_confirmation.md` | `PASS — PAIRED REFERENCE ONLY; NO INDIVIDUAL PIPELINE DECISION`. Macro F1 0.64360, weighted F1 0.65572, balanced accuracy 0.62621, combined major/destroyed recall 0.61842 and 87 dangerous false negatives. Major-damage recall/F1 are 0.44928/0.49600; destroyed recall/F1 are 0.74444/0.80240. Training took 25.9354 min. All 16 scientific checks pass, population and roles are unchanged, augmentation is zero and Laura remains 0/0. Descriptively versus B00 seed 59, macro F1 is +0.02903 but combined severe recall is -0.07018 and dangerous false negatives are +16, illustrating why the next R160 comparison must remain paired at seed 71. Permission consumed and repeat blocked. R160/flips seed 71 remain unrun and unauthorized |
| 2026-08-31 | Y8-UAV-R160-SEED71-SCIENTIFIC-AUTH-v1 | R160 seed-71 scientific authorization and zero-epoch preflight | Same frozen 3,242-case population, 2,270 TRAIN / 972 VALIDATION across five known sources; R160 160 px dataset; completed B00 seed-71 control and seed-59 summaries fixed by hash | Exactly one 30-epoch CPU run, seed 71, batch 16, AMP off, deterministic, zero augmentation, all 30 checkpoints and 570 evaluations against B00 seed 71; then frozen R160 five-seed aggregation without training | R160 seed 71 authorized, not started; 4/6 prepared future runs complete; flips seed 71 unauthorized | `configs/yolov8_uav_r160_seed71_scientific.json`; `scripts/run_yolov8_uav_r160_seed71_scientific.py`; `tests/test_yolov8_uav_r160_seed71_scientific.py`; `docs/preprocessing/yolov8_uav_r160_flips_five_seed_confirmation.md` | `PREFLIGHT PASS — READY FOR MIGUEL'S ONE-SHOT TERMINAL COMMAND`. All 3,242 inputs pass with 2,270/972 roles, model 0, epochs 0, zero augmentation and Laura 0/0. B00 seed 71 config/summary/handoff and seed-59 B00/R160 summaries are hash-verified. Timing projects 47.927 training minutes plus 17.731 minutes for fresh checkpoint evaluation, about 65.658 minutes total. Permission is consumed immediately before model loading; failure does not authorize retry. Completion computes the preregistered five-seed R160 decision without extra training, but pipeline change still requires Miguel's review. Flips seed 71, another seed/candidate, split remap, external service and final-event access remain unauthorized |
| 2026-09-01 | Y8-UAV-R160-SEED71-SCIENTIFIC-v1 | R160 seed-71 paired result and formal five-seed R160 confirmation | Same frozen 3,242-case population, 2,270 TRAIN / 972 VALIDATION across five known sources; paired B00/R160 summaries for seeds 17/29/43/59/71 | Exactly one 30-epoch CPU R160 seed-71 run with zero augmentation, 30 checkpoints and 570 evaluations; preregistered five-seed aggregation without further training | Seed 71 selected epoch 28 / confidence 0.75; 5/6 future runs complete; R160 five-seed rule complete | `reports/yolov8_uav/Y8-UAV-R160/seed71/summary.json`; `reports/yolov8_uav/Y8-UAV-R160/seed71/comparison_to_b00_seed71.json`; `reports/yolov8_uav/Y8-UAV-R160/seed71/handoff.json`; `reports/yolov8_uav/Y8-UAV-R160/five_seed_confirmation.json`; `configs/yolov8_uav_r160_seed71_scientific.json` | `PASS — FORMAL FIVE-SEED DECISION KEEP; PIPELINE REVIEW PENDING`. Seed 71 versus B00: equal-source macro F1 +0.02195, pooled macro F1 +0.01940, weighted F1 +0.02322, balanced accuracy +0.01828, major recall unchanged, destroyed recall +0.07778 and dangerous false negatives -3. Segmentation is mixed: coverage/Dice/foreground mean IoU -0.04424/-0.03537/-0.02885, mask mAP50-95 +0.04545. Five-seed primary mean +0.04617 with 95% interval [+0.02491,+0.06743]; all five mean source deltas positive; leave-one-seed/source checks positive; mean major/destroyed recall +0.00435/+0.04667 and dangerous false negatives -3.8. All eight confirmation checks and all 16 seed-71 checks pass; Laura 0/0. Claim is limited to paired within-known-source comparison. Permission consumed, retry blocked, Flips seed 71 unauthorized; Miguel must review before changing the pipeline or authorizing Flips |
| 2026-09-01 | Y8-UAV-FLIPS-SEED71-SCIENTIFIC-AUTH-v1 | R160+flips H/V seed-71 scientific authorization and zero-epoch preflight | Same frozen 3,242-case population, 2,270 TRAIN / 972 VALIDATION across five known sources; completed R160 seed-71 control, all prior confirmation summaries and R160 five-seed `KEEP` report fixed by hash | Exactly one 30-epoch CPU run, seed 71, batch 16, AMP off and deterministic; independent exact H/V reflections with probability 0.5 per axis in TRAIN only; VALIDATION clean; all 30 checkpoints and 570 evaluations; then frozen flips five-seed aggregation without training | Flips seed 71 authorized, not started; 5/6 runs complete; no further confirmation run or retry authorized | `configs/yolov8_uav_flips_seed71_scientific.json`; `scripts/run_yolov8_uav_flips_seed71_scientific.py`; `tests/test_yolov8_uav_flips_seed71_scientific.py`; `docs/preprocessing/yolov8_uav_r160_flips_five_seed_confirmation.md` | `PREFLIGHT PASS — READY FOR MIGUEL'S ONE-SHOT TERMINAL COMMAND`. All 3,242 inputs pass with 2,270/972 roles, model 0, epochs 0 and Laura 0/0. Required prior artifacts and R160 five-seed `KEEP` match registered hashes. Historical flips timing projects 46.075 training minutes plus 9.316 minutes for fresh checkpoint evaluation, about 55.391 minutes total. Permission is consumed immediately before model loading; failure does not authorize retry. Completion computes the preregistered five-seed flips-vs-R160 decision without extra training. No other seed/candidate, split remap, external service or final-event access is authorized; final pipeline freezing still requires Miguel's review |
| 2026-09-01 | Y8-UAV-FLIPS-SEED71-SCIENTIFIC-AUTH-v1 | R160+flips H/V seed-71 scientific result and five-seed closure | Same frozen 3,242-case population, 2,270 TRAIN / 972 VALIDATION and five known sources; paired R160 seed-71 control; seeds 17/29/43/59/71 aggregated by the rule registered before seeds 59/71 | One authorized 30-epoch deterministic CPU run; 30 checkpoints and 570 checkpoint-threshold pairs; frozen five-seed aggregation without training | Seed 71: equal-source macro F1 +0.01637, macro/weighted F1 +0.01954/+0.00826, balanced accuracy +0.04333, major/destroyed recall +0.11594/0, dangerous FN -23 and all four registered segmentation deltas positive; Kennedy source -0.06632. Five seeds: primary mean +0.01843, CI 95 [-0.00061,+0.03747], mean major/destroyed recall +0.03768/+0.01111, dangerous FN -7.0; 7/8 frozen checks pass | `reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/seed71/summary.json`; `reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/seed71/comparison_to_r160_seed71.json`; `reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/seed71/handoff.json`; `reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/five_seed_confirmation.json`; `docs/preprocessing/yolov8_uav_r160_flips_five_seed_confirmation.md` | `REJECT` for Flips versus R160 under the preregistered five-seed rule because the paired 95% interval crosses zero; positive safety, segmentation and mean-primary signals remain documented but do not override the failed gate. R160 remains formal `KEEP` versus B00. All six confirmation runs are complete, permission consumed, retry and further runs blocked, Laura 0/0. Evidence is within-known-source only. Final owner pipeline freeze awaits Miguel's explicit review |
| 2026-09-01 | Y8-UAV-P07-GSD03-R160-NO-TRAINING-AUDIT-v1 | P07 deterministic 3 cm/pixel treatment under the selected R160 control | Same frozen 3,242-case population, 2,270 TRAIN / 972 VALIDATION, five known sources and same 20 representative TRAIN buildings | Native crop resampled bilinearly to 3 cm/pixel, then bilinearly fitted to the exact R160 control content dimensions; exact R160 geometry, labels, nearest-neighbour validity, padding and zero augmentation retained | No seed, model, timing epoch, scientific epoch or model-quality metric; full-population renderer diagnostics only | `configs/yolov8_uav_p07_gsd03_r160_audit.json`; `scripts/audit_yolov8_uav_p07_gsd03_r160.py`; `reports/yolov8_uav/Y8-UAV-P07-GSD03-R160/no_training_audit.json`; `docs/preprocessing/yolov8_uav_p07_gsd03_r160_audit.md`; `tests/test_yolov8_uav_p07_gsd03_r160_audit.py` | `REJECT_NO_TRAINING_REDUNDANT_PHYSICAL_SCALE_AND_INTERPOLATION_ONLY`. The intermediate target has at most 0.3922% rounding error, but final physical scale delta is exactly 0 for all 3,242 buildings because the same tight crop is refitted to R160. Geometry/label/validity changes are 0/0/0; every RGB differs through the extra interpolation, with 57.55% mean changed pixels and 0.833/255 mean absolute difference. Models/epochs/external accesses 0 and Laura 0/0. This closes GSD03-R160 only; A05 and the broader scope reduction remain unapproved |
| 2026-09-01 | Y8-UAV-PREPROCESSING-FREEZE-v1 | Owner-approved UAV development-pipeline freeze and advisor evidence review | Reuses the frozen 3,242-case population and all registered evidence; no new data, model inference or selection metric | Apply the proposed phase-11 scope reduction; retain UAV-P01, original released polygon with 0% context, direct R160 and native RGB/255; exclude augmentation, fixed GSD, exterior processing and DSM | No model, timing epoch, scientific epoch, new metric, external access or final-event read | `reports/yolov8_uav/Y8-UAV-PREPROCESSING-FREEZE-v1/decision.json`; `docs/preprocessing/yolov8_uav_preprocessing_freeze_advisor_rationale.md`; `tests/test_yolov8_uav_preprocessing_freeze.py` | `FROZEN_DEVELOPMENT_PIPELINE_AWAITING_ADVISOR_REVIEW`. R160 remains formal five-seed `KEEP`; flips remains formal `REJECT`. A05 is scope-closed without converting its one-seed `NEEDS FULL DATA — INCONCLUSIVE` result into a reject; R256 is recorded as promising versus B00 but not selected over R160; P08 alternatives are not claimed empirically inferior; DSM remains `BLOCKED`. Original exhaustive phase-11 repetition scope is reduced by Miguel's explicit approval. No more run or Laura access is authorized |
| 2026-09-02 | Y8-UAV-ORTHO-LOOO-v1 | Advisor-requested strict orthomosaic split and recall-priority resampling preregistration | Existing 3,242-case R160 population; the historical 2,270/972 within-source roles are retained only as provenance and are not reused as fold roles | Five leave-one-orthomosaic-out folds; each complete source, flight, sequence, building and duplicate group stays in one role. Future candidate is class-only `1/sqrt(training-fold class count)` resampling versus a fresh ordinary-sampling R160 control in every fold; final epoch 30 and confidence 0.50 are fixed before evaluation | Metadata only; five folds prepared and audited; models 0, epochs 0, metrics 0, training unauthorized | `configs/yolov8_uav_orthomosaic_looo.json`; `scripts/build_and_audit_yolov8_uav_orthomosaic_looo.py`; `reports/yolov8_uav/Y8-UAV-ORTHO-LOOO-v1/split_audit_summary.json`; `docs/preprocessing/yolov8_uav_orthomosaic_looo.md`; `tests/test_yolov8_uav_orthomosaic_looo.py` | `PASS_WITH_LIMITATIONS — PREPARED, NOT TRAINED`. Every case is validation once and train four times; all mandatory overlap checks are zero and Laura remains sealed. Recall for major/destroyed is primary; an absolute macro-F1 delta down to -0.01 is tolerable only with safety improvement. Idalia has one destroyed case, so that fold/class cell is descriptive and cannot enforce the 0.05 guardrail alone. Recommended `bootstrapping` means paired hierarchical uncertainty estimation, not training bagging; advisor meaning remains to be confirmed. Historical within-source results are not rewritten, but future resampling selection must use these strict folds |
| 2026-09-04 | Y8-UAV-ORTHO-RESAMPLE-S17 | Seed-17 class-only tempered resampling under strict leave-one-orthomosaic-out evaluation | Same frozen 3,242-case R160 population; five fresh ordinary-sampling controls and five paired `1/sqrt(training-fold class count)` replacement-sampling candidates | Final epoch 30 and threshold 0.50 fixed before evaluation; no checkpoint/threshold selection on held-out sources; each building evaluated once per condition; priority safety recall, dangerous-FN and supported-cell guardrails | 10/10 authorized runs, 300/300 epochs and 10/10 fixed evaluations completed. Control→candidate: pooled macro F1 0.42358 → 0.42732 (+0.00374), equal-orthomosaic macro F1 0.38561 → 0.38387 (-0.00174), combined major/destroyed safety recall 0.64069 → 0.54161 (-0.09908), major recall -0.05870, destroyed recall -0.09091, dangerous FN 272 → 347 (+75) | `configs/yolov8_uav_orthomosaic_resampling_seed17.json`; `scripts/run_yolov8_uav_orthomosaic_resampling_seed17.py`; `scripts/validate_yolov8_uav_orthomosaic_resampling_seed17_results.py`; `reports/yolov8_uav/Y8-UAV-ORTHO-RESAMPLE-S17/summary.json`; `reports/yolov8_uav/Y8-UAV-ORTHO-RESAMPLE-S17/validation.json`; `tests/test_yolov8_uav_orthomosaic_resampling_seed17.py` | `REJECT_AT_SEED17_GUARDRAIL_FAILURE` for this exact candidate. The macro-F1 floor passes under both pooled and equal-orthomosaic readings, but safety recall falls, dangerous FN increase, and four supported source/class cells breach -0.05. Independent raw-prediction QA reproduces every decision-driving metric; source/group overlap, external access and Laura reads are zero. Seeds 29/43, retries and bootstrap remain unauthorized. An open wording mismatch—pooled versus equal-orthomosaic macro F1, and binary safety recall versus mean exact severe recall—does not affect this rejection but must be resolved before another experiment |
| 2026-09-07 | Y8-UAV-ORTHO-RESAMPLE-S17-ERROR-REVIEW-v1 | Local paired error and visual diagnosis; no new experiment | Existing 3,242 paired out-of-fold R160 buildings, 757 severe; seed 17, fixed epoch 30 and confidence 0.50 | Reconstruct saved metrics and decompose severe-flag transitions; inspect 45 deterministic, outcome-stratified R160 examples; review saved sampling audit and training curves | 128 new severe-flag failures minus 53 recoveries = +75 dangerous FN. Of the new failures, 122 are matched underclassifications and 6 lack a valid match; 111/122 underclassifications have selected-class confidence >=0.70. Kennedy Green and Ft Myers contribute 64/75 net; major/destroyed contribute +50/+25. No new failure has alpha-invalid pixels inside its polygon. Visual appearances are heterogeneous; no causal mechanism or label error established | `docs/preprocessing/yolov8_uav_resampling_error_review.md`; `scripts/analyze_yolov8_uav_resampling_errors.py`; `tests/test_yolov8_uav_resampling_error_review.py`; individual evidence and illustrated report remain ignored under `outputs/local_context/yolov8_uav_resampling_error_review/` | Diagnostic review complete; exact candidate remains `REJECT_AT_SEED17_GUARDRAIL_FAILURE`. Causal explanations and any next experiment remain `PENDING`. All 12 relevant tests pass; saved metrics and source/group isolation rechecked. Models, new epochs, external accesses and final-event source reads: zero. Metric-wording conflict remains open and must be resolved before another experiment; no new sampling, loss, threshold, seed or bootstrap selected or authorized |
| 2026-09-07 | Y8-UAV-ORTHO-RFS-S17-PREP-v1 | Preparation of controlled class repeats with complete-cycle coverage and fixed training budget | Same 3,242 R160 development buildings and five strict orthomosaic folds; only TRAIN class counts define repeat factors sqrt(max count / class count) | Preserve previous target class proportions; carry longer repeat cycles across 30 fixed N-draw epochs, batch 16; no model, training, timing or new inference | Index-only real loader audit passes all 150 fold/epochs: 389,040 presentations and 24,390 batches; 6,672 optimizer updates planned, not executed. Mean unique/N-block rises from 61.1–62.3% to 74.5–77.6%; all buildings occur in every complete repeat cycle, with the final cycle explicitly truncated. Maximum realized class-share error is 0.1613 percentage points. Same 45 R160 visual inputs remain hash-identical; 12 tests pass | `configs/yolov8_uav_orthomosaic_repeat_factor_seed17.json`; `scripts/yolov8_uav_repeat_factor_sampling.py`; `scripts/prepare_yolov8_uav_repeat_factor_seed17.py`; `tests/test_yolov8_uav_repeat_factor_sampling.py`; `docs/preprocessing/yolov8_uav_repeat_factor_seed17_preparation.md`; ignored local schedule/audit/visual evidence under `outputs/local_context/yolov8_uav_repeat_factor_seed17/` | `PENDING`: sampler/proposal preparation passes with runtime limitations; no predictive improvement demonstrated. Previous candidate remains rejected. Primary recall and macro-F1 aggregation choices await Miguel; model-trainer integration and runtime trace remain necessary before scientific execution. Five new seed-17 candidates are proposed, zero authorized; existing-control reuse is conditional on equivalence. No later seed, threshold search, bootstrap, external access or final-event read |
| — | — | — | — | — | — | — | — |

# Frozen UAV development pipeline

This table records the owner-approved development configuration under the
existing within-known-source evidence. It is frozen for advisor review, not
validated for unseen-event generalization. Any exception after advisor input
requires a new explicit, preregistered decision before Hurricane Laura is read.

| Stage | Selected configuration | Supporting experiment | Decision date |
|---|---|---|---|
| Invalid-pixel handling | `alpha > 0`; black RGB fill; zero mask-loss weight for alpha-invalid pixels; reject only when polygon-invalid fraction is strictly greater than 0.50 | UAV-P01 / `Y8-UAV-PROTOCOL-v1` | 2026-08-05 |
| Building ROI/context | 0% building bounding box; preserve aspect ratio and square-pad; do not add the tested 10% margin at 160 px | UAV-P04 / `Y8-UAV-COMBO-M10-R160-CLOSURE-v1` | 2026-08-21 |
| Polygon/mask handling | Original released polygon; no manual correction or added deterministic buffer | UAV-P05 | 2026-08-01 |
| Input size/interpolation | YOLO: 160×160, preserve aspect ratio, symmetric black square padding, bilinear RGB and nearest-neighbor alpha/masks. R256 remains a documented, promising but non-selected advisor question | `Y8-UAV-R160` five-seed `KEEP` / UAV-P06 | 2026-09-01 |
| Development split | Five leave-one-orthomosaic-out folds; one complete source is VALIDATION and the other four are TRAIN in each fold. Historical 2,270/972 roles remain provenance only for prior comparisons | `Y8-UAV-ORTHO-LOOO-v1` | 2026-09-02 |
| GSD/scale handling | Direct R160 handling; do not add the rejected GSD03 intermediate resampling | `Y8-UAV-P07-GSD03-R160-NO-TRAINING-AUDIT-v1` | 2026-09-01 |
| RGB normalization | Native YOLO RGB/255; ImageNet/UAV standardization not selected | UAV-P08 exact-processor equivalence | 2026-09-01 |
| Geometric augmentation | None; no flips or rotations | UAV-A01 | 2026-08-02 |
| Photometric augmentation | None; no brightness, contrast, gamma, or saturation jitter | UAV-A02 | 2026-08-02 |
| Translation/crop augmentation | None; no source-window translation or independent positional crop jitter | UAV-A03/UAV-A04 | 2026-08-03 |
| Zoom/resolution augmentation | None; no centered zoom or train-only resolution degradation | UAV-A04 | 2026-08-03 |
| Shadow augmentation | None; mild-shadow seeds 29/43 are scope-closed and unrun, while the favorable severe-class seed-17 signal remains documented for advisor review | UAV-A05 / `Y8-UAV-PREPROCESSING-FREEZE-v1` | 2026-09-01 |
| Gaussian-noise augmentation | None; formal seed-17 result remains `NEEDS FULL DATA — LARGE DETERIORATION`, operationally closed `REJECT`; no later Gaussian seed | UAV-A07 | 2026-08-30 |
| DSM usage | None in the RGB pipeline; `BLOCKED`, not rejected, because matched DSM coverage is 0/5 sources | UAV-M01 / `Y8-UAV-PREPROCESSING-FREEZE-v1` | 2026-09-01 |

# References

1. Hasan, F., Yeum, C. M., Lesani, A., and Costa, R. (2026). [Graph-Attention Network for Spatially-Aware Post-Hurricane Building Damage Assessment from UAV Imagery](https://doi.org/10.5194/isprs-annals-XI-3-2026-101-2026).
2. Manzini, T., Perali, P., Karnik, R., and Murphy, R. (2024). [CRASAR-U-DROIDs: A Large Scale Benchmark Dataset for Building Alignment and Damage Assessment in Georectified sUAS Imagery](https://arxiv.org/abs/2407.17673).
3. Manzini, T., Perali, P., Murphy, R. R., and Merrick, D. (2025). [Challenges and Research Directions from the Operational Use of a Machine Learning Damage Assessment System via Small Uncrewed Aerial Systems at Hurricanes Debby and Helene](https://arxiv.org/abs/2506.15890).
4. Manzini, T., Perali, P., and Murphy, R. R. (2026). [Deploying Rapid Damage Assessments from sUAS Imagery for Disaster Response](https://doi.org/10.1609/aaai.v40i47.41474).
5. Corley, I., Robinson, C., Dodhia, R., Lavista Ferres, J. M., and Najafirad, P. (2024). [Revisiting Pre-trained Remote Sensing Model Benchmarks: Resizing and Normalization Matters](https://openaccess.thecvf.com/content/CVPR2024W/PBVS/html/Corley_Revisiting_Pre-trained_Remote_Sensing_Model_Benchmarks_Resizing_and_Normalization_Matters_CVPRW_2024_paper.html).
6. Fan, C.-L. (2026). [High-Resolution UAV Image Classification of Land Use and Land Cover Based on CNN Architecture Optimization](https://doi.org/10.32604/cmc.2026.077260).
7. Scheele, S., Picchione, K., and Liu, J. (2025). [LADI v2: Multi-label Dataset and Classifiers for Low-Altitude Disaster Imagery](https://openaccess.thecvf.com/content/CVPR2025W/EarthVision/html/Scheele_LADI_v2_Multi-label_Dataset_and_Classifiers_for_Low-Altitude_Disaster_Imagery_CVPRW_2025_paper.html).

# Update checklist for every completed step

- [ ] Change status to `Complete` in the candidate summary.
- [ ] Add exact code/configuration used.
- [ ] Add dataset subset and manifest identifier.
- [ ] Add seed count.
- [ ] Fill the results table.
- [ ] Add at least one representative visual comparison.
- [ ] Add metric plots or confusion matrices where useful.
- [ ] Document relevant failure cases.
- [ ] Record computational cost if materially changed.
- [ ] Set the decision to `KEEP`, `REJECT`, or `NEEDS FULL DATA`.
- [ ] Explain the final decision in one concise paragraph.
- [ ] Add the run to the experiment log.
- [ ] If retained, update the final frozen UAV pipeline table.


## RFS five-run execution authorization (2026-09-08)

Miguel explicitly authorized exactly five sequential seed-17 RFS candidate trainings with fixed evaluation, launched from one terminal command. The existing five ordinary controls are reused after equivalence checks. Sampler and treatment remain as prepared on 2026-09-07; the separate execution configuration preserves that historical preparation. Five-fold real-loader preflight and 25 RFS tests pass, with zero models, training epochs or new inference in this implementation block. Actual optimizer traces are required during the scientific runs. Scientific decision: `PENDING`; both unresolved recall definitions and macro-F1 aggregations will be reported without selecting one from results. No extra controls, training retries, seeds, external services or final-event reads are authorized. See `docs/preprocessing/yolov8_uav_repeat_factor_seed17_execution.md` for scope, files, tests, leakage checks and limitations.


<!-- RFS-S17-EXECUTION-COMPLETE-2026-09-08 -->
## RFS seed-17 execution completion

Five candidate runs completed with 30 epochs each and fixed epoch-30/confidence-0.50 evaluation. The 3,242 paired OOF predictions and 6,672 actual optimizer updates passed verification. Scientific decision: `PENDING` owner metric-definition resolution; no automatic KEEP. See `reports/yolov8_uav/Y8-UAV-ORTHO-RFS-S17/summary.json` and `validation.json`. Final-event source reads and external accesses: zero.


## RFS seed-17 post-run review (2026-09-08)

Independent verification of the five completed runs passes: 150 epochs, 160 checkpoint hashes, 3,242 paired OOF buildings, all source/group isolation checks and 6,672 observed optimizer updates. Versus ordinary R160, pooled macro F1 improves 0.42358 → 0.45513 and equal-orthomosaic macro F1 0.38561 → 0.39554, but binary severe safety recall declines 0.64069 → 0.59313 and dangerous false negatives increase 272 → 308. Exact major recall improves 0.31957 → 0.34565; destroyed recall declines 0.68013 → 0.63973. Three supported source/class cells breach the -0.05 safeguard. All four registered conditional metric interpretations yield `REJECT`; the formal scientific decision remains `PENDING` owner wording resolution. Recommendation: retain ordinary R160 and do not promote this candidate or advance seeds. Same 45 representative image hashes verified; review of new visual prediction panels remains pending. No new model, epoch, inference, threshold search, external access or final-event read in this review. See `docs/preprocessing/yolov8_uav_repeat_factor_seed17_execution.md` for the full comparison, paired error analysis, limitations and files changed.

## Severe positive classification-loss preparation (2026-09-09)

Miguel selected the proposed ordinary-control visual review and preparation of
one asymmetric classification-loss comparison. Candidate `Y8-UAV-SEVERE-POS2-S17`
is **PENDING**, preparation only. No scientific training or inference was started.
The hypothesis addresses the control's 242 severe underclassifications and 30
unmatched severe buildings while retaining ordinary image coverage. Fifty native
R160 examples were reviewed with original target boundaries: the same 45 earlier
anchors plus 5 deterministically selected additions. The review supports testing
the hypothesis with limitations; it neither certifies all labels nor demonstrates
predictive improvement. No labels or preprocessing decisions changed.

The isolated adapter uses training-only positive BCE weights `[1,1,2,2]` in the
existing four-class order, retaining soft targets, original normalization,
ordinary validation loss and UAV-P01 masking. It is not a grouped binary loss or
a resampler. False alarms and calibration may worsen. The planned comparison
retains the same five strict folds, ordinary controls, seed 17, 30 epochs and fixed
epoch 30/confidence 0.50 evaluation. The five-run cost is estimated from 267.53
historical control training minutes, plus evaluation; new overhead is unmeasured.

Preparation audit PASS: 9,726 original assets and 3,242 target masks verified,
all source/group checks passed, model-free loaders match original batches and
ordinary index draws, and historical RFS implementations remain unchanged.
29 synthetic loss/gradient, alpha-validity and error-review regression tests pass.
The two decision-metric definitions remain pending Miguel's explicit answer;
neither silence nor this preparation resolves the historical conflict. Scientific
execution also needs guarded runtime orchestration and separate authorization.
No new dependency, external access, final-event read, Git operation or deployment.
See [the preparation record](docs/preprocessing/yolov8_uav_severe_positive_seed17_preparation.md)
for the treatment, same-sample evidence, files, limitations and exact next gate.

## Proportional stratified training-bootstrap preparation (2026-09-11)

Miguel selected `Y8-UAV-STRATIFIED-BOOTSTRAP` for preparation. Scientific decision:
**PENDING**. Draw a fixed TRAIN bootstrap per model, with replacement and exact
original counts in each source/class stratum; preserve those multiplicities for
30 shuffled N-draw epochs. The proposed seeds 17/29/43 produce a 15-bag index bank,
not training authorization. Original R160/alpha/polygons, four-class loss,
ordinary validation and the five strict source folds remain unchanged. The
positive-loss proposal is parked with its PENDING decision, not combined.

Preparation PASS: 9,726 assets and 3,242 saved targets verified; five original
control checkpoints and historical source hashes match; source/group isolation
passes. Real index loaders replay 450 epochs, 1,167,120 presentations and 73,170
batches. First image-batch/argument checks pass for all 15 configurations; full
image-stream and optimizer observation remain future runtime requirements.
Each fixed bag contains 62.33–63.98% distinct TRAIN buildings; the three-bag union
covers 93.95–95.25%. Exact class/source counts are preserved, including the Idalia
destroyed singleton. Same 50 representative images remain hash-identical and are
shown with membership counts. These statistics are not predictive results.
34 bootstrap, frozen sampler and alpha-validity tests pass.

Run scope is pending: five individual pilots (~4.46 h), fifteen bootstrap members
(~13.38 h), or fifteen bootstrap plus ten new ordinary controls (~22.29 h), all
plus evaluation. The matched ensemble comparison separates bootstrap from simply
combining models. Ensemble fusion is not yet implemented or selected; it must
use no held-out targets, and existing compact caches cannot support mask/full-score
averaging. Metric wording remains explicitly unresolved. No new scientific
training, inference, external access or final-event read occurred. Method choice
does not resolve scope, fusion or metric questions. See
[the preparation record](docs/preprocessing/yolov8_uav_stratified_bootstrap_preparation.md)
for the frozen sampling algorithm, evidence, limitations and remaining gate.

## Bootstrap 25-run plan and first pilot block authorization (2026-09-11)

Miguel accepted the matched 25-new-training plan and requested manual blocks of
at most five hours, starting with five individual bootstrap models. First-block
candidate `Y8-UAV-BOOTSTRAP-PILOT-S17` is execution-ready; the assistant has not
started scientific training or inference. The other twenty trainings are later
manual blocks, not automatic advancement by this command. No additional approval
of the unchanged overall 25-run plan is needed.

Following acceptance of the preceding recommendation, the prospective bootstrap
rule is fixed: pooled binary severe safety recall must improve, dangerous false
negatives must not increase, and equal-source mean macro F1 may decline by at
most 0.01 absolute. Retain exact major/destroyed recall safeguards for supported
source/class cells. Historical decisions and wording are preserved. The pilot
receives an explicit pass/fail screen but the overall experiment stays PENDING
until the planned ensemble comparison is evaluated; individual failure cannot
reject that untested hypothesis.

The first-block sampler, prepared bags, R160 inputs, alpha handling, four-class
loss, five strict folds, 30-epoch budget and fixed epoch 30/confidence 0.50 remain
unchanged. The supervisor caps the full invocation at five hours, with a stop
reserve and process-group termination. It avoids starting a training without
estimated remaining time, reuses verified complete runs, and refuses automatic
partial-training resume/retry. Completed artifacts remain local. A first
invocation may leave training or evaluation pending; no completion is promised
within a wall-time estimate.

48 execution/deadline/report, bootstrap, sampler and alpha tests pass. The full
model-free preflight verifies 9,726 files, 3,242 targets, reference metrics,
source/group isolation and all five real loaders. Runtime registration pins
89 code/config/input files. No scientific model, epoch or new inference in this
implementation block. The future equal-member YOLO fusion rule is recorded
before pilot outcomes; its adapter/parity tests remain required before ensemble
execution and do not enter the current individual pilot. No dependency install,
external service, final-event read, Git mutation or deployment. See
[the first-block execution record](docs/preprocessing/yolov8_uav_bootstrap_pilot_seed17_execution.md)
for the command, exact budget, continuation behavior, files and limitations.


<!-- BOOTSTRAP-PILOT-S17-COMPLETE-2026-09-11 -->
## Bootstrap individual seed 17 pilot completion

Five trainings and fixed evaluations completed; 3,242 paired OOF buildings and 6,672 optimizer updates verified. Individual pilot screen: `FAIL_REGISTERED_CRITERIA`. Overall scientific decision remains PENDING: the three-member ensembles and remaining twenty trainings have not been evaluated by this block. See the ignored local bootstrap pilot summary and execution state. No external or final-event access.

## Bootstrap individual pilot numerical review (2026-09-11)

All five trainings/evaluations completed within 4 h 8 min 41 s. Numerical post-run
verification PASS: 89 registered hashes, 9,726 inputs, 3,242 original targets,
160 checkpoint hashes, 150 sequential epochs and 6,672 optimizer updates; full
saved metrics and decision checks reproduced exactly. Control→bootstrap: severe
safety recall 0.64069 → 0.54029, dangerous FN 272 → 348, equal-source macro F1
0.38561 → 0.36481, pooled macro F1 0.42358 → 0.40625, exact major recall
0.31957 → 0.21739 and destroyed recall 0.68013 → 0.63636. All four pilot safeguards
fail, including five supported source/class cells. Paired errors show 133 new
failures and 57 recoveries; severe underclassifications rise 242 → 312 and unmatched
severe buildings 30 → 36. Numerical data do not establish the causal mechanism.

Individual screen: `FAIL_REGISTERED_CRITERIA`; no promotion. Parent experiment
remains `PENDING` until the registered ensemble comparison is evaluated. The
unchanged 25-run plan has twenty new trainings remaining, beginning with a
separate manual seed 29 bootstrap block. No next-block launch or method change
in this review. Same 50 input images verified; human review of new prediction
panels remains pending. No executable changes, new models, epochs, inference,
external access or final-event reads. Details and limitations are appended to
`docs/preprocessing/yolov8_uav_bootstrap_pilot_seed17_execution.md`; numerical
evidence is ignored under the local pilot output directory.


## Strict-source R160 H/V flips preparation and authorization (2026-09-13)

Miguel selected `Y8-UAV-ORTHO-FLIPS-S17`: exactly five new seed 17 models and
fixed evaluations against the five verified ordinary controls, with each complete
orthomosaic held out once. The bootstrap extension is deferred; its ensemble
hypothesis remains untested/PENDING. Historical within-source flips REJECT is
unchanged. The new question is whether exact reflections improve transfer across
orthomosaics while preserving severe-damage evidence. Scientific decision: PENDING.

Reuse the unchanged p=0.5-per-axis TRAIN-only H/V transform, ordinary native
sampling, R160/polygons/alpha/weights/loss, 30 epochs and fixed epoch 30/confidence
0.50 evaluation. Retain binary severe-recall priority, nonincreasing dangerous FN,
equal-source macro-F1 floor -0.01 absolute and supported exact-class safeguards.
No automatic KEEP, further seed/candidate or final-event access.

Preparation PASS: 9,726 assets, 3,242 targets, strict source/group isolation,
paired control provenance/arguments and all held-out tensors verified. All four
transform states pass on all 3,242 buildings (12,968 checks). The assistant
visually reviewed the same 50 prior severe-error representatives in 200 views;
this verifies transforms, not all labels or predictive improvement. Actual new
training/optimizer traces remain pending runtime. Sixteen new execution tests
pass. Of 52 broader tests, 50 pass; two historical advisor tests already expected
obsolete B00-seed 71 global state before this change, rather than the completed
bootstrap pilot. Their frozen files are preserved and the limitation is recorded.

The manual command caps each invocation at five hours, reuses complete runs and
refuses partial-training retry/resume. Existing controls took 267.53 training
minutes; row-scaled historical flips median/mean estimates are 268.48/318.73
minutes, excluding checks/evaluation. No five-hour completion guarantee. Outputs
remain ignored/local. No new model, epoch, inference, download, dependency,
external service, Git mutation or deployment during preparation. See
[the strict-source flips record](docs/preprocessing/yolov8_uav_orthomosaic_flips_seed17.md)
for the exact command, evidence, limitations and changed files.


<!-- ORTHO-FLIPS-S17-COMPLETE-2026-09-13 -->
## R160 + flips seed 17 pilot completion

Five trainings and fixed evaluations completed; 3,242 paired OOF buildings and 6,672 optimizer updates verified. Individual pilot screen: `FAIL_REGISTERED_CRITERIA`. Single-seed scientific decision remains PENDING until result review; no automatic KEEP or next seed. See the ignored local strict-source flips summary and execution state. No external or final-event access.


## Strict-source flips numerical post-run review (2026-09-14)

Five trainings/fixed evaluations completed in 4 h 15 min 32 s; training took
253.5963 minutes. Verification PASS: 100 registered hashes, 9,726 assets,
3,242 original target masks, 160 checkpoint hashes, 150 epochs and 6,672
optimizer updates. Observed ordinary sample streams match the pinned native
reconstruction; paired-control training arguments match. Full metrics and the
fixed decision are reproduced exactly from saved predictions. Original reports
and execution preflight remain unchanged. No new model, epoch or inference.

| Metric | Ordinary control | R160 + flips |
|---|---:|---:|
| Pooled macro F1 | 0.42358 | 0.51708 |
| Equal-source mean macro F1 | 0.38561 | 0.45902 |
| Weighted F1 | 0.47073 | 0.54389 |
| Balanced accuracy | 0.48518 | 0.54044 |
| Binary severe safety recall | 0.64069 | 0.63804 |
| Exact major-damage recall | 0.31957 | 0.44348 |
| Exact destroyed recall | 0.68013 | 0.67003 |
| Dangerous false negatives | 272 | 274 |
| Severe targets without a valid matched detection | 30 | 61 |
| All targets without a valid matched detection | 69 | 182 |

Macro F1 improves in all five orthomosaics, but primary recall and dangerous-FN
requirements fail. Supported exact-recall guardrails also fail for Kennedy
 destroyed (-0.08333, n=24), Ft Myers major (-0.17647, n=51), and Ida destroyed
(-0.13043, n=69). The screen remains `FAIL_REGISTERED_CRITERIA`; scientific
candidate **PENDING**, ordinary control retained, no automatic KEEP. Historical
within-source flips decisions are unchanged. One seed does not establish
stability or unseen-event generalization.

Paired diagnosis: 90 new severe failures versus 88 rescues. Severe
underclassifications decrease 242 → 213, but severe unmatched targets rise
30 → 61. Kennedy contributes 80 of the 113 additional unmatched targets of all
classes (20 → 100). A valid match requires confidence≥0.50 and ignore-aware
mask-IoU≥0.50; these counts alone do not distinguish confidence, geometry or
complete absence of a proposal. Nonsevere targets flagged severe by the
selected matched prediction decrease 426 → 274; this is not the detector's total
false-positive count. These findings are descriptive, not causal proof.

The numerical review leaves future prediction-panel visual review PENDING.
Next gate: Miguel reviews the classification/detection tradeoff before any
further training or method change. Bootstrap and the positive-loss proposal
remain deferred. No final-event read, external service, Git mutation or
publishing. Local detailed evidence: `yolov8_uav_orthomosaic_flips_seed17/postrun_review.json`.


## Strict-source flips cached detection review (2026-09-14)

Saved-prediction numerical and visual review is complete. The ordinary control
is R160 with the fixed margin-zero crop/alpha treatment, no augmentation and
ordinary sampling without replacement. All original paired evaluations remain
at epoch 30/confidence 0.50/mask-IoU 0.50.

All-class new misses 163 minus recovered matches 50 explain the net increase 113.
Of 163 new misses, 155 retain a geometry-qualified proposal below confidence 0.50;
seven fail geometry with a confident proposal and one fails both criteria.
Among 45 new severe misses, 40 have a geometry-qualified low-confidence proposal,
four fail geometry alone and one fails both. The best geometric proposal in
those 40 predicts a severe class in 21 and a nonsevere class in 19. Lowering a
threshold therefore does not automatically recover severe recognition.
Kennedy contributes 80 net all-class misses (97 new, 17 recovered).

The assistant inspected 56 paired examples across 10 sheets: all 45 new severe
misses, three deterministic recovered severe examples and eight Kennedy
nonsevere losses. Original images/targets are verified. Displays show original
target contours and saved prediction boxes; predicted mask pixels were not
cached, so pixel-level predicted-mask review remains unavailable. Selection is
outcome-stratified, not blinded; no labels or training method changed.

Eight diagnostic tests pass; all 100 frozen hashes and original results remain
unchanged, ten prediction caches and strict source/group isolation rechecked.
No model, training, inference, final-event source read or external action.
Scientific decision remains **PENDING**, screen `FAIL_REGISTERED_CRITERIA`,
ordinary R160 retained. Any future threshold study needs an explicit protocol
with separate selection and evaluation; no threshold has been selected or
changed and no further run is authorized. See
[the diagnostic record](docs/preprocessing/yolov8_uav_orthomosaic_flips_error_review.md)
for counts, limitations, reproducible code and changed files.


## R160 + flips with separate OR safety alerts prepared (2026-09-14)

New owner-authorized cached-prediction exploration `Y8-UAV-FLIPS-OR-ALERT-S17`,
scientific decision **PENDING**, ready for manual evaluation. Preserve the
original flips detector output and add one alert per existing building crop
if either model has any severe-class proposal with confidence≥0.50. The rule
uses prediction fields only, including when a higher-scoring nonsevere proposal
exists. Ground-truth labels and mask-IoU are evaluation-only; they cannot choose
an alert or select the better model. No threshold search, training or inference.

Compare each individual model and OR using the same crop-alert rule. This is
a different endpoint from historical matched-mask severe recall; report both
separately. Measure added severe alerts, false alarms and review workload per
source/event/class. OR cannot reduce either TP or FP relative to its constituents;
no false-alarm budget has been selected and there is no automatic KEEP. Retaining
flips macro F1 is by identity of its untouched detector output, not evidence of
an improved single classifier. Proposal geometry is a secondary diagnostic only.

Thirteen behavioral tests pass, including target independence, paired tradeoffs,
original-output preservation and synthetic report/rerun verification. The real
check-only launcher passed in 0.74 seconds:100 frozen hashes, ten caches,
3,242 OOF buildings and 56 original image/target pairs. Synthetic visual QA
passes. No new alert metrics have been calculated during preparation. Miguel
will run the one-command evaluation and review its 56 new panels and report.
Original flips scientific criteria remain failed; bootstrap, positive-loss and
new seeds remain deferred. No final-event source access, external service or
Git mutation. See [the OR-alert protocol and command](docs/preprocessing/yolov8_uav_flips_or_alerts_seed17.md).


## OR crop-alert execution and independent review (2026-09-14)

`Y8-UAV-FLIPS-OR-ALERT-S17` completed in 1.4877 seconds with no new model,
training or inference. Independent reconstruction PASS for all 3,242 paired
alerts/drivers, global/source/event/class metrics and equal-source means.
All 100 historical hashes, 11 analysis hashes and 13 result artifacts verify.
Original detector metrics are exactly unchanged and source/group isolation
passes. The assistant reviewed all 10 new sheets (56 paired representatives);
labels are unchanged and predicted mask pixels remain unavailable.

| Crop-alert system | Severe alerted /757 | Severe without alert | False alerts | Review count | Precision |
|---|---:|---:|---:|---:|---:|
| Ordinary R160 | 525 (69.35%) | 232 | 493 | 1018 | 51.57% |
| R160 + flips | 508 (67.11%) | 249 | 306 | 814 | 62.41% |
| OR combination | 601 (79.39%) | 156 | 613 | 1214 | 49.51% |

Relative to R160, OR adds 76 severe alerts and 120 false alerts:196 extra reviews,
1.58 extra false alerts per severe recovery. Relative to flips, it adds 93 severe
alerts and 307 false alerts:400 extra reviews. Kennedy accounts for 87 of 120
extra false alerts versus R160; Ida adds 25 severe alerts with one extra false
alert. Idalia adds 38 false alerts and zero severe recoveries versus flips.
No per-source rule was selected after observing these differences.

The endpoint is crop-level review alerts without target-IoU gating; it is not
the historical matched-mask severe recall. Twelve of 601 severe OR-alerted
crops lack an activating severe proposal with mask-IoU≥0.50. Flips macro F1
0.51708, matched severe recall 0.63804 and coverage 0.94386 remain unchanged by
identity, not as a newly improved fused classifier or segmenter. OR necessarily
preserves both TP and FP from either constituent; recall gain alone is not a
confirmation criterion. The current 56-image cohort is selected on previous
errors and cannot estimate visual-pattern prevalence.

Scientific decision **PENDING**. The observed recovery/workload tradeoff is
promising for a separately authorized paired-seed replication if review cost
is acceptable. No false-alarm budget or KEEP decision was approved. Another
seed on the same sources would assess training variability, not unseen-event
generalization. Performance against a single model at matched alert workload
has not been established. Thresholds and rule are unchanged; no new training,
inference or final-event access is authorized. The original flips screen
remains failed and its historical decisions unchanged.

Local review artifacts: `yolov8_uav_flips_or_alerts_seed17/postrun_review.json`,
`visual_review.json` and `revision_es.md`. Original registered results remain
intact, including their historical at-execution visual-review-pending flag;
the new review supersedes that progress flag without rewriting the results.
No code/configuration changed in this review. Scientific record, registry and
ignored operational handoff updated; no Git mutation or external action.


<!-- PAIRED-SEED29-PREPARATION-2026-09-14 -->
## Paired seed 29 replication of strict-source R160 and H/V flips

**PENDING — authorized preparation and manual execution, 2026-09-14.** Miguel accepted replication with five new R160 controls and five new paired H/V flips models, seed 29 for both, in manually launched blocks of at most five hours. Original folds, initialization, training budget, alpha rules, epoch 30 and confidence 0.50 remain frozen. The prediction-only severe crop OR rule is unchanged; it is reported separately from the classifiers and does not rewrite their outputs. Both seeds 17 and 29 must be reported; no best-seed selection, threshold search, untouched-event claim or automatic KEEP. The same 56 representative buildings support subsequent visual review. Historical seed 17 results and within-source decisions remain intact. No new training or inference is run during preparation. See [`docs/preprocessing/yolov8_uav_paired_seed29.md`](docs/preprocessing/yolov8_uav_paired_seed29.md).

Preparation verification: 23 relevant tests passed, shell syntax passed, and all five real paired loaders passed without a model. All 3,242 held-out tensors and original targets are preserved; 9,726 input files and 132 registered source/evidence hashes verified. Native trace observation does not consume global Python/NumPy/Torch RNG. Zero scientific runs/inferences started; ready for Miguel's first manual control block. Actual training traces and new prediction review remain pending.


<!-- PAIRED-SEED29-CONTROL-REVIEWED-2026-09-14 -->
## Paired seed 29: ordinary-control block completed

**PENDING — controls complete, paired flips still outstanding (2026-09-14).** All five R160 seed 29 controls and fixed epoch 30/confidence 0.50 evaluations independently verified: 150 epochs, 160 checkpoint hashes, 6,672 optimizer updates, 3,242 OOF buildings, intact frozen code/evidence and strict source/group isolation. Full cached metrics reproduce. Macro F1 0.46022951 (equal-source 0.39324268); mask-matched severe recall 0.64200793; dangerous false negatives 271. Complete block 248.62 minutes. This control-only result cannot establish a flips/OR improvement; both seeds will be retained. No new training/inference during review. Five seed 29 flips runs remain unstarted and already authorized for Miguel's next manual invocation, capped at five hours. No methodology, threshold, code/configuration, final-event or external changes. Local evidence: `outputs/local_context/yolov8_uav_paired_seed29/control_postrun_review.json`.


<!-- PAIRED-SEED29-COMPLETE-REVIEWED-2026-09-15 -->
## Paired seed 29 completed: flips and fixed crop-alert replication

**PENDING — both seeds reviewed, 2026-09-15.** All ten seed 29 runs/evaluations verified: 300 epochs, 320 checkpoints, 13,344 optimizer updates, 3,242 unique OOF buildings; all frozen implementation and result hashes intact. Pooled/source/event/modality/calibration metrics reproduced for both seeds and all crop-alert decisions/counts independently reconstructed. Strict source/group separation preserved; the same 56 visual pairs reviewed without relabeling.

Flips increase macro F1 in all five sources of both seeds: global 0.42358 → 0.51708 and 0.46023 → 0.50324. Mask-matched severe FN 272 → 274 and 271 → 264, respectively. The individual screen fails in both seeds; seed 29 still loses exact destroyed recall beyond the registered guardrail in Kennedy and Ida. These exact-class losses are distinct from binary severe-alert misses.

At the fixed prediction-only crop endpoint, OR improves severe recall 69.35 → 79.39% and 68.30 → 79.66%, recovering 76/86 additional severe crops for 120/163 additional false alerts versus each paired R160. OR severe misses 156/154, total false alerts 613/543, precision 49.51/52.62%; no classification output or threshold changed. The recovery/workload magnitude replicates, while OR recall/false-positive monotonicity is structural. No matched-workload single-model superiority, independent doubled sample or untouched-event generalization has been established.

All authorized runs are consumed. No more training or inference is authorized; next action is review of the workload tradeoff and advisor discussion before any newly specified study. No false-alarm budget or KEEP approved. Original historical within-source decisions remain unchanged. Runtime/configuration and original scientific artifacts unchanged; only the registry and ignored local review/handoff updated. Validation used completed caches, with zero new training/inference or external/final-event accesses. Review evidence: `outputs/local_context/yolov8_uav_paired_seed29/revision_es.md`.


<!-- MATCHED-WORKLOAD-COMPLETE-REVIEWED-2026-09-15 -->
## Severe crop alerts at equal review workload, seeds 17/29

**PENDING — authorized cached analysis completed and independently reviewed, 2026-09-15.** The same twenty epoch 30 caches, 3,242 OOF buildings and 757 severe cases support seven fixed strategies. Review quotas were frozen before the new calculation from existing mixed-OR confidence 0.50 alerts, matched inside each of five held-out sources:1214 reviews at anchor 17 and 1146 at anchor 29. Global workload matching is secondary. No target labels/masks enter the scores or ranking; no absent scores are padded and no operating threshold is selected.

Primary severe TP (ordinary/flips/mixed/ordinary-pair 17+29):579/603/601/591 at anchor 17 and 585/587/603/597 at anchor 29. Mixed OR gains 22/18 severe cases over the single ordinary control at equal workload, versus the previous 76/86 gains at unequal workloads. Versus flips it loses 2/gains 16: no consistent winner. Mixed alerts 7/16 more truly destroyed crops than flips; ordinary-pair alerts still more destroyed but fewer severe cases overall. Per-source, event, binary class and equal-source metrics accompany pooled results. These are crop alerts, not exact classification or mask-matched recall. Prior failed destroyed guardrails remain unchanged.

The global-workload sensitivity check also lacks a consistent mixed-versus-flips winner. Ordinary-pair at fixed 0.50 gives 589 TP, 623 FP, 168 FN and 1212 reviews. Both seeds reuse the same development buildings; the pair is shared between workload anchors. No significance or untouched-event claim. Decision PENDING, KEEP false; discuss acceptable review cost and relative severe-subclass priorities before separately specifying another study. Bootstrap bagging remains untested/deferred; this ordinary-model pair is not a bootstrap ensemble.

Verification:12 implementation tests passed; independent raw-cache reconstruction reproduced 22,694 scores, 35 complete decision/metric sets, 7 full curves and 84 attainable boundaries. All 53 study-registered input/code hashes, 132 parent source/evidence hashes, 13 parent outputs and 21 original new artifacts remain intact. Strict source/group separation passes. Two figures and all 12 sheets of the same 56 examples reviewed; original image/target hashes preserved, no relabeling or selection changes. No new training/inference, external action or final-event reads; original computation 16.95 seconds.

New code/configuration/tests and scientific record are confined to this cached study. Registry and ignored operational handoff updated; generated figures, examples and reports remain local/ignored. No prior runtime or scientific artifact rewritten. See [`docs/preprocessing/yolov8_uav_matched_workload_seed17_29.md`](docs/preprocessing/yolov8_uav_matched_workload_seed17_29.md). No new seed, inference, training, member selection, threshold or external action authorized.


<!-- ORTHO-SHADOW-S17-PREPARED-2026-09-27 -->
## Strict-source soft-shadow seed 17 screen prepared — 2026-09-27

`Y8-UAV-ORTHO-SHADOW-S17`: **PENDING**, authorized for manual execution, not
yet trained. Exactly five new YOLOv8n-seg/R160 seed 17 models, one per existing
whole-orthomosaic holdout, versus the five verified ordinary controls. Reuse
the frozen shadow10-25 transform (TRAIN probability 0.5, hard building coverage
10–25%, transmission 0.70–0.85); no flips or other treatment is combined.
Hypothesis: illumination robustness may improve severe recognition under
strict source holdout. The historical within-source result is preserved.

Keep original sampling, alpha policy, inputs, labels, optimizer arguments,
30 epochs, final epoch 30/confidence 0.50. The existing severe-priority screen
and supported source/class safeguards remain fixed. Validation is clean;
Laura remains sealed. No KEEP from this single-seed pilot.

Preparation PASS: 18 new tests plus 5 alpha tests, 9,726 input files and 3,242
targets verified, source/group isolation, all 3,242 held-out tensors identical
to control, 9,726 shadow renders, 97,260 deterministic parameter draws, and
50 visually reviewed examples. Minority-class transform effects are reported
in the linked record. Zero scientific models, epochs or new inference during
preparation. The five-hour manual launcher conserves completed work and stops
on partial training; no automatic retry, next seed or rotation candidate.

Scientific record and changed-file list:
`docs/preprocessing/yolov8_uav_orthomosaic_shadow_seed17.md`.
Next authorized action: Miguel launches the shadow command. Next action that
needs separate authorization: any later seed, candidate, method/threshold
change or final-event access after reviewing the completed shadow result.


<!-- ORTHO-SHADOW-S17-COMPLETE-2026-09-27 -->
## R160 + sombras seed 17 pilot completion

Five trainings and fixed evaluations completed; 3,242 paired OOF buildings and 6,672 optimizer updates verified. Individual pilot screen: `FAIL_REGISTERED_CRITERIA`. Single-seed scientific decision remains PENDING until result review; no automatic KEEP or next seed. See the ignored local strict-source shadow summary and execution state. No external or final-event access.


<!-- ORTHO-SHADOW-S17-REVIEWED-2026-09-28 -->
## Strict-source soft-shadow pilot reviewed — 2026-09-28

**PENDING — registered pilot screen FAILS; KEEP false.** Five seed 17 runs and
fixed evaluations independently reviewed, 3,242 paired OOF buildings and 757
severe cases. Severe recall 0.64069 → 0.67635; severe false negatives 272 → 245
(84 recoveries, 57 losses). Pooled macro F1 0.42358 → 0.41859 and equal-source
macro F1 0.38561 → 0.38318. Exact major recall 0.31957 → 0.26522; destroyed
0.68013 → 0.76431. The primary severe gain and F1 floor pass, but supported
major recall fails in Kennedy (70/196 → 31/196) and Idalia (5/24 → 2/24).
These exact-class losses are distinct from binary severe misses.

All 111 frozen source/evidence hashes, 9,726 inputs, 3,242 original masks,
160 checkpoint hashes, 150 epochs, 6,672 optimizer updates and fixed evaluation
integrity verified. Full pooled/source/event/UAS/calibration metrics reproduce;
independent classification and guardrails agree. Source/group isolation and
clean validation pass; Laura remains sealed. All 50 fixed visual pairs and
five shadow loss figures reviewed; no labels or parameters changed. Late
validation segmentation loss rises despite falling training loss, also in
controls. Segmentation/coverage decline slightly. No convergence-to-zero,
statistical significance or unseen-event claim from this single seed.

Recommendation: do not adopt this exact shadow profile or prioritize another
seed. Scientific decision remains PENDING for owner review; no further
candidate preparation/execution is authorized. All five training authorizations
are consumed. Original report, models, configuration and runtime are preserved.
Only scientific records and ignored additive review/handoff were updated;
no new training, inference, Git operation, external action or final-event read.

Detailed metrics, verification, limitations and changed-file list:
`docs/preprocessing/yolov8_uav_orthomosaic_shadow_seed17.md`.
Local review: `outputs/local_context/yolov8_uav_orthomosaic_shadow_seed17/revision_es.md`.


<!-- ORTHO-FLIPS-BRIGHTNESS-S17-PREPARED-2026-09-28 -->
## 2026-09-28 — Prospective strict-source flips + mild brightness screen

Decision: **PENDING**. Owner-accepted preparation of five new seed 17 R160 + frozen
H/V flips + multiplicative brightness [0.90,1.10] models, 30 epochs, TRAIN only.
Primary incremental comparison against five existing flips controls; additionally
require the same severe-priority criteria against five ordinary R160 controls.
No brightness-alone arm or interaction claim. The model/loss, sample order, masks,
whole-source split and fixed epoch 30/confidence 0.50 evaluation remain unchanged.
The 9,726-render/97,260-draw audit and same 50 representative images validate
implementation, not efficacy. Scientific confirmation remains pending new results.
Historical photometric/flip decisions remain unchanged; no global auto-contrast,
median denoising, shadows or rotations are reinstated. Final-event data stays sealed.
See [registered protocol](docs/preprocessing/yolov8_uav_orthomosaic_flips_brightness_seed17.md).
No scientific model or inference was started during preparation. No automatic later
seed/candidate, Git/remote action, installation, publication or deployment.

Preparation completion: five-fold loader/data/control preflight PASS, no source/group
overlap, all 3,242 validation tensors bit-identical, 160 source/evidence hashes
verified. 23 experiment tests plus 5 alpha-validity tests PASS. No scientific
training or inference started. Ready for Miguel's manual command. All artifacts
remain local and ignored; no new binary/data/private file in the versionable set.


<!-- ORTHO-FLIPS-BRIGHTNESS-S17-COMPLETE-2026-09-28 -->
## R160 + flips + brillo seed 17 pilot completion

Five trainings and fixed evaluations completed; 3,242 paired OOF buildings and 6,672 optimizer updates verified. Individual pilot screen: `FAIL_REGISTERED_CRITERIA`. Single-seed scientific decision remains PENDING until result review; no automatic KEEP or next seed. See the ignored local strict-source flips_brightness summary and execution state. No external or final-event access.


<!-- ORTHO-FLIPS-BRIGHTNESS-S17-REVIEWED-2026-09-29 -->
## Completed strict-source flips + brightness pilot reviewed — 2026-09-29

**PENDING — both registered comparisons FAIL; KEEP false.** Recommendation:
do not add this exact brightness profile to flips or prioritize another seed.
Five seed 17 trainings and fixed evaluations completed and were verified on
3,242 paired OOF buildings, including 757 severe cases. No new training or
inference occurred during review.

| Metric | Ordinary R160 | Flips | Flips + brightness |
|---|---:|---:|---:|
| Pooled macro F1 | 0.42358 | 0.51708 | 0.51707 |
| Equal-source mean macro F1 | 0.38561 | 0.45902 | 0.44067 |
| Binary severe recall | 0.64069 | 0.63804 | 0.61427 |
| Severe false negatives | 272 | 274 | 292 |
| Exact major recall | 0.31957 | 0.44348 | 0.41522 |
| Exact destroyed recall | 0.68013 | 0.67003 | 0.61953 |

Incremental versus flips: 71 severe recoveries and 89 losses, net 18 additional
severe false negatives. All four registered checks fail. Supported exact-class
recall failures: Kennedy major 91/196 -> 71/196; Fort Myers destroyed 125/148 ->
106/148; Idalia major 6/24 -> 3/24. San Carlos and Ida improve binary severe recall;
Kennedy, Fort Myers and Idalia decline. The single destroyed Idalia case remains
descriptive. Versus ordinary R160: 92 recoveries and 112 losses; five exact-class
source guardrails fail. No metric or endpoint was changed after seeing outcomes.

Weighted F1, coverage and segmentation improve slightly versus flips, but do
not satisfy the registered severe-priority objective. The nearly unchanged
pooled macro F1 hides the poorer equal-source mean and severe sensitivity.
Training losses decrease and remain finite; flips and flips+brightness training
curves are very similar. Validation segmentation plateaus above training, with
mixed differences between treatments. Validation classification is volatile in
Ida and rises late in Kennedy. No validation-to-zero claim or retrospective
checkpoint selection; fixed epoch 30/confidence 0.50 retained.

Verification PASS: 160 frozen implementation/evidence hashes; 9,726 input files;
3,242 original target masks and bit-identical held-out tensors; 160 candidate
checkpoint hashes, 150 epochs and 6,672 actual optimizer updates. Source/group
isolation passes. Full pooled/source/event/UAS/calibration metrics reproduce;
independent class counts, paired transitions and both rule comparisons agree.
All 50 fixed visual examples in three conditions and five loss figures reviewed.
Figures show original target outlines and cached predicted boxes; predicted
mask pixels are unavailable in caches. Total invocation 255.22 minutes;
training 253.11 minutes. Original scientific artifacts and execution code preserved.

One seed on repeatedly used development sources cannot establish statistical
significance or unseen-event generalization. No brightness-alone arm identifies
an independent brightness effect or interaction. This is not a blanket rejection
of photometric augmentation. Flips remains a provisional comparator, not an
automatic KEEP under the severe-priority rule. Laura remains sealed.

Only the UAV registry, this experiment's protocol and four ignored continuity
records were updated; additive review code, figures and evidence remain ignored.
Existing preparation tests (23 experiment, 5 alpha) were unchanged; review checks
validate real completed artifacts instead of repeating unchanged tests. No new
versionable data, binary or credential; no Git/remote/external/final-event action.
All five training authorizations are consumed. Scientific decision remains PENDING
for Miguel's review. Any later seed/candidate or method/threshold change requires
separate authorization; none was prepared or started.

Detailed record and changed-file list: `docs/preprocessing/yolov8_uav_orthomosaic_flips_brightness_seed17.md`.
Local review: `outputs/local_context/yolov8_uav_orthomosaic_flips_brightness_seed17/revision_es.md`.


<!-- LIGHTWEIGHT-MODEL-SELECTION-PREPARED-2026-09-29 -->
## Lightweight model-selection discussion draft — 2026-09-29

**PENDING — planning only, no new scientific run authorized.** Miguel requested
proceeding with the proposed lightweight-model comparison preparation and asked
whether small rotations had already been tested. A non-executable proposal and
protocol now separate crop classification from damage-plus-geometry evaluation.
The required output remains unresolved; no current task/metric is silently replaced.
Conditional classifier shortlist: MobileNetV3 Small, MobileNetV3 Large,
EfficientNet-B0, with plain R160 and frozen H/V-flips arms. Static metadata are
verified from the installed official Torchvision package; no current SOTA or
measured speed claim. External literature consultation permission is pending.

ROT3 clarification: ±3 degrees, probability 0.5, seeds 17/29/43, 90 scientific
epochs total, fit-inside geometry. Historical mean equal-source macro F1 delta
-0.00070256, pooled macro F1 +0.01117327, dangerous FN +1.6667. It remains
`NEEDS FULL DATA — INCONCLUSIVE`. These are within-source results with the
historical checkpoint/threshold selection protocol, not current whole-orthomosaic
holdouts. No strict-source ROT3 repetition has been completed or authorized here.
Its old result does not prove ineffectiveness under the corrected split.

The conditional first classifier block would require ten runs; all three models
would require thirty. Both are proposals, with zero runs authorized. Model task,
common endpoint, loss/optimization recipe, exact weights and feasibility must be
resolved before execution. MSE/RMSE/focal definitions are retained for discussion;
no loss grid, threshold change or numeric-label regression is silently activated.
Prior candidate decisions remain unchanged. Laura remains sealed.

Changed files and validation are recorded in
`docs/preprocessing/uav_lightweight_model_selection_proposal.md`;
`configs/uav_lightweight_model_selection_proposal.json` is explicitly non-executable.
All checks use local metadata and completed historical reports. No model instance,
new training/inference, data/weight download, dependency installation, external
service, Git state mutation or publication. Private continuity stays ignored.


## UAV-MNV3S-R160-FLIPS-S17 — first classifier block authorized (2026-09-29)

Decision: **PENDING**. Miguel selected damage category only for each existing
building crop and requested the executable first lightweight-model block.
Protocol: `docs/preprocessing/uav_mobilenet_v3_small_seed17.md`; frozen config:
`configs/uav_mobilenet_v3_small_seed17.json`. This supersedes the previous
lightweight proposal's unresolved output task and zero-run authorization.

Exactly ten new MobileNetV3 Small trainings: plain R160 and frozen TRAIN-only
H/V flips across the same five whole-orthomosaic development folds, seed 17,
30 epochs with epoch 30 evaluation. No additional architecture, candidate, seed
or loss grid is authorized. Cross-entropy and a common AdamW/cosine recipe are
fixed for the first comparison. All four categories receive argmax decisions;
this classifier endpoint does not include detection, masks or abstention.
Historical YOLO scores must not be treated as a direct architecture leaderboard.

The dataset-specific flip hypothesis is reduced orientation shortcuts without
losing building evidence. Controlled paired comparisons include macro/weighted
F1, balanced accuracy, per-class metrics, confusion, calibration and severe
recall/misses/false alerts, separated by source/event/UAS. Retain severe-priority
safeguards; one seed never automatically yields KEEP. Quantitative efficacy
remains pending manual execution. Loss curves do not need to reach zero.

Offline preparation rechecked 3,242 buildings, 757 severe cases, five complete
source holdouts and 9,726 unique inputs. The original group/duplicate isolation
audit is preserved; all samples occur in validation exactly once per arm.
No Laura source is read. Four exact reflection states and normalization round
trips preserve source pixels; 97,260 per-sample/epoch flip decisions match the
frozen implementation. Five local visual sheets cover the same 20 source/class
representatives; full canvases, evidence and invalid black fill are preserved.
Alpha rejection stays strictly >50% polygon-invalid; no rejected step is restored.

Software validation uses synthetic images/models, manually calculated metric
fixtures and real MobileNet forward/backward checks, not UAV efficacy runs.
Pretrained compatibility and runtime/convergence await the manual launch.
The approximately 10 MB official ImageNet weight download requires Miguel's
separate `DESCARGAR` consent in Terminal before that one external action.
No download, installation or scientific training occurred during preparation.

The launcher limits each compute invocation to five hours, preserves completed
models and evaluations, refuses partial-training retries, and never advances to
another model or seed. All models, predictions, visuals, logs and private
continuity records remain in ignored local output. See the protocol's file list
and local preparation validation for checks and limitations. No Git mutation,
remote communication or deployment.


### UAV-MNV3S-R160-FLIPS-S17 — SSL initialization repair (2026-09-29)

Decision remains **PENDING**; no scientific training has started. The first
owner-authorized pretrained download failed because local Python had no default
CA trust roots. The launcher now supplements default trust with the existing
certifi CA bundle, retaining certificate and hostname verification. No package
installation or global setting change. Existing explicit consent persists only
for the same download URL, destination and size bound.

The exact approved official checkpoint was downloaded and its hash verified;
strict loading plus synthetic four-class inference passed.23 targeted tests
passed, including empty-trust-store repair and scoped consent reuse. Frozen
scientific config, data, labels, split, transforms and training recipe are
unchanged. The pre-training launcher source fingerprint was refreshed with a
local copy of the previous registration retained. All binary artifacts remain
ignored/local; no final-event data, Git mutation or deployment.

Next action: Miguel reruns the same manual ten-run classifier launcher using
the already verified weights. Other models/seeds remain unauthorized. Details:
`docs/preprocessing/uav_mobilenet_v3_small_seed17.md`; local validation:
`outputs/local_context/uav_mobilenet_v3_small_seed17/ssl_repair_validation.json`.


### UAV-MNV3S-R160-FLIPS-S17 — clean compute-window pause (2026-09-29)

Decision remains **PENDING**. Three of ten 30-epoch trainings and fixed evaluations
are complete: Kennedy Green plain/flips, San Carlos plain. The five-hour
window's admission guard stopped before starting San Carlos flips; no partial
training exists. Read-only verification passed for all 90 saved epoch models,
training traces, prediction hashes/populations and cached metrics. No new model
load, training or inference occurred in this review.

Seven runs remain within the original authorization. Miguel can manually rerun
the same command; it reuses completed work and continues with San Carlos flips
in a new bounded window. No scientific config, data split, augmentation, model
or seed changed, and no additional experiment is authorized. See local
`outputs/local_context/uav_mobilenet_v3_small_seed17/window_end_review.json`.
Progress documentation and local continuity updated; no code change requiring
new tests, no generated/private binary added to versionable files, and no Git,
remote or final-event action. No efficacy conclusion is drawn from a partial block.


### UAV-MNV3S-R160-FLIPS-S17 — owner removes elapsed-time cap (2026-09-29)

Decision remains **PENDING**. Miguel explicitly requested removal of the
five-hour limit so the existing block finishes in one invocation. Three complete
trainings/evaluations are retained; seven remain. This supersedes earlier
five-hour execution instructions for this block. No extra model, seed, loss
or candidate is authorized. Errors, manual interruption and partial-training
refusal remain active. The supervisor waits without a computation timeout.

Scientific config equality was checked except for block_budget. The archived
original config/registration and exact completion hashes explicitly authorize
reuse of the three original runs. All models, traces, predictions and completion
records are unchanged. New runs record the new execution fingerprints; changing
scientific settings is not covered by this compatibility exception.

28 tests passed, including continuation beyond simulated five-hour boundaries,
seven remaining runs after three complete, no supervisor timeout, cancellation,
and provenance-tampering rejection. Full data preflight and read-only validation
of the three completed runs passed. No new scientific training or inference was
started, no final-event data were accessed and no dependencies downloaded.

Changed: execution config, Python/shell launchers, classifier provenance checks,
tests, protocol and registry; ignored local continuity/audit also updated. No
generated/private binary was added to versionable files; no Git/remote action.
Next: manually launch the same command to finish this block with no elapsed-time
limit. Additional architectures/seeds/phases require separate authorization.


### UAV-MNV3S-R160-FLIPS-S17 — complete independent review (2026-09-30)

Formal decision: **PENDING**. Ten 30-epoch trainings and ten fixed evaluations
completed; authorization for this block consumed. Independent cached-prediction
recalculation reproduced all pooled, source, event and UAS classification metrics,
calibration, confusion matrices and safeguards. All 300 checkpoint hashes, traces,
paired initialization/order, 48,780 updates and 778,080 presentations verified.
The same 3,242 development buildings (757 severe) appear once per arm; the
frozen grouping audit and current fold manifests pass isolation checks.

Plain versus flips: macro F1 0.54844803 vs 0.54846033; weighted F1 0.57980028
vs 0.57933809; balanced accuracy 0.55838838 vs 0.54252841; equal-source macro F1
0.48403599 vs 0.48036164. Severe recall 0.65653897 vs 0.60766182; severe misses
260 vs 297; severe false alerts 314 vs 237. Flips recovers 60 severe buildings but
loses 97 previously recognized ones. Exact destroyed recall 0.64309764 vs
0.57239057; six of nine supported major/destroyed source cells regress by
more than 0.05. Flips passes only 1/4 registered safeguards.

Operational recommendation: do not adopt flips for MobileNetV3 Small under
this recipe from this seed. Plain is a provisional reference, not a deployment
or a confirmed best model. This result does not overturn previous YOLO-specific
findings and is not a direct cross-task architecture ranking. Idalia destroyed
support is only 1; it remains included in all metrics, excluded only from the
n>=20 safeguard. Source outcomes are heterogeneous; no significance claim.

All ten curves show the lowest validation CE in epochs 1–4 and higher final
validation CE while training loss decreases. Overfitting/source shift and
overconfidence need attention: ECE 0.31354/0.30253. Keep epoch 30 as registered;
min-loss epochs are diagnostics only. Do not select checkpoints retrospectively
or infer their unmeasured F1. Proposed next preparation: grouped inner-TRAIN
validation and a common stopping/selection recipe before committing another
architecture budget. Any changed recipe requires a new comparable Small
baseline and separate approval. No new protocol, loss, model or seed is launched.

Evidence: `docs/preprocessing/uav_mobilenet_v3_small_seed17.md` and ignored
`outputs/local_context/uav_mobilenet_v3_small_seed17/completion_review_20260930/`.
Five-source representative input evidence and ten loss panels were reviewed.
Independent metrics checked against hand-calculated fixtures. No frozen code
changed, so no new training tests were necessary. All original results/models
remain unchanged; no new training/inference, final-event read, dependency,
external access, Git mutation or publication occurred. Documentation and local
continuity updated; new review artifacts remain ignored.


<!-- ORTHO-SHADOW-S29-S43-PREPARED-2026-10-01 -->
## Strict-source shadow replication seeds 29/43 prepared — 2026-10-01

`Y8-UAV-ORTHO-SHADOW-S29-S43`: **PENDING; PREPARED, SCIENTIFIC EXECUTION LOCKED**.
Miguel explicitly authorized local preparation of two additional seeds, not
training/inference. Replicate the same seed 17 soft-shadow profile and severe/
exact-class safeguards under the existing five whole-orthomosaic folds. No
original profile, data, label, split, checkpoint/threshold rule or result changes.

Three separately selectable manual blocks: five seed 29 shadows against the
five equivalent completed ordinary controls; five new seed 43 ordinary controls;
then five paired seed 43 shadows. Planned new total 15 trainings/evaluations,
450 epochs, roughly 12–13 training hours excluding overhead. Retain the inherited
five-hour invocation window and partial-training refusal; never auto-transition.
The seed 43 argument template is not a trained comparator. Existing seed 17 control/
shadow and seed 29 control runs are immutable, 15 reused trainings overall.

Preparation evidence: 19 software tests plus 5 alpha tests pass; 19,452 transform
renders and 194,520 parameter draws, all geometry/validity/labels preserved.
All ten sheets with the same 50 severe-error examples per seed reviewed; minority
class diagnostics included. Real-loader audit across both seeds passes 9,726
unique inputs, 3,242 original targets, 6,484 identical validation tensors and zero
registered source/group leakage. New scientific models/epochs/inferences: 0.
Pin 153 historical/new implementation hashes and 595 artifacts across reused runs,
including 480 checkpoint hashes. Reuse seed 29 only after comparing actual native
sample and optimizer streams, initial weight/input provenance and all arguments.

Evaluation reports each seed's complete metric suite, source/class safeguards,
curves and paired descriptive mean/SD/range. Seeds reuse the same 3,242 buildings;
no independent tripled sample, best-seed selection, ensemble, unregistered CI,
retrospective checkpoint/threshold selection, unseen-event claim or automatic KEEP.
The seed 17 exact-major failures remain; binary severe gains do not erase them.
Laura stays sealed. No new architecture, loss, external research, download,
installation, Git mutation, publication or deployment is authorized.

Scientific protocol and full changed-file list:
`docs/preprocessing/yolov8_uav_orthomosaic_shadow_confirmation.md`.
Local preparation evidence: ignored
`outputs/local_context/yolov8_uav_orthomosaic_shadow_confirmation/`.
Next explicit authorization: the first `shadow29` block only, five trainings and
fixed evaluations versus its completed paired seed 29 ordinary controls.
Later control43/shadow43 blocks require their own authorization.

## UAV-PRETRAINED-LINEAR-R160-S17 — three-encoder manual screen prepared — 2026-10-01

**Decision: PENDING; no scientific runs executed during preparation.** Miguel
requested three pretrained candidates and code to run one experiment per model
in Terminal. Prepare DINOv3 ViT-S/16, ConvNeXt V2 Tiny and LingBot-Vision Small.
The prospective protocol is
`docs/preprocessing/uav_pretrained_model_screen_seed17.md`; exact recipe, immutable
weight revisions/full SHA-256 and dependency versions are in
`configs/uav_pretrained_model_screen_seed17.json`.

Question: which frozen pretrained representation supports the best damage
classifier under the same R160 input and linear-head training recipe? Frozen
encoder/eval/no gradients; native average pooling; feature statistics fitted
only on each fold's TRAIN features. Five existing whole-source folds, 3,242
buildings, 757 severe, seed 17,30 fixed epochs, unweighted CE/AdamW/cosine,
no augmentation or new pixel preprocessing. Three extractions, 15 head fits,
450 head epochs; no model-specific tuning or retrospective checkpoint choice.
Individual dataset-specific hypotheses are recorded in the config.

Evaluation reuses the full validated classification metric suite, including
source/event/modality, minority classes, severe misses/false alerts and
calibration. Report macro-F1 and severe-recall leaders separately. Nominate for
multiseed review by severe recall with registered equal-source F1 and supported
major/destroyed recall safeguards; do not adopt automatically. One seed is a
screen, not confirmatory evidence. Real curves and metrics are generated only
after Miguel's manual runs.

Preparation evidence: 16 new offline software tests and 5 alpha tests pass;
all 3,242 RGB/validity/target asset hashes and five frozen folds audited;
class counts 1,520/965/460/297; every sample validation once, no registered
source/building/equivalent-group overlap. Same 20 source/class samples across
all candidates; normalization round-trip is pixel-exact and the local input
sheet was visually reviewed. Laura asset reads 0. No rejected preprocessing
reintroduced. Existing runs and decisions remain unchanged.

Limitations: source holdout is not uniformly event holdout; fixed R160 is below
nominal pretrained resolutions, especially LingBot 512; frozen heads do not
measure the best full fine-tuning result. No localization is added and no direct
score ranking against YOLO's detection endpoint or fully fine-tuned MobileNet.
Pretraining-corpus overlap cannot be certified. ConvNeXt V2 is a mature 2023
comparator; LingBot is 2026 and uses a timm-adopted converted checkpoint whose
published parity is not independently verified here.

The assistant did not install packages, download weights, or execute these
scientific experiments. Public literature/source/metadata reads were within
Miguel's requested research. Real package/weight compatibility remains pending:
manual setup checks actual architectures on zeros; each verified real weight
must pass a strict-load R160 synthetic check before extraction. Installer and
downloads each require typed Terminal consent under AGENTS.md. All packages,
weights, caches, logs and results stay ignored/local under outputs/local_context.
No Git state mutation, remote publication or deployment.

Current preparation focus is this manual three-model screen. The earlier
shadow29/control43/shadow43 preparation is preserved with its execution locks.
Next exact actions requiring consent: isolated four-package installation
(`INSTALAR`), then each model's licensed pinned weight download (`DESCARGAR`).
Scientific execution is limited to Miguel's explicit individual Terminal
launches. No partial scientific retry/resume, extra model/seed/augmentation,
fine-tuning, localization or final-event action is authorized.

## UAV-PRETRAINED-SEG-R160-S17 — segmentation + damage comparison prepared — 2026-10-01

**Decision: PENDING; the preceding classification-only proposal is superseded.**
Miguel explicitly clarified that each new model must find/segment the building
and classify its damage, with directly comparable metrics. The old launcher
and registration are retired; no classification-only scientific run occurred.
Use `docs/preprocessing/uav_pretrained_segmentation_seed17.md`,
`configs/uav_pretrained_segmentation_seed17.json` and
`bash scripts/run_uav_pretrained_segmentation.sh setup`.

Three prepared systems: DINOv3 ViT-S/16, ConvNeXt V2 Tiny and LingBot-Vision
Small, each with frozen pretrained spatial encoder plus the same newly trained
joint five-pixel-class decoder. Output: predicted building component/mask,
four-class damage and confidence. No ground-truth mask, polygon, box, label or
prompt enters prediction. All components are predicted from RGB features.

Direct endpoint comparison against all five verified historical YOLOv8n-seg
ordinary controls: exact 3,242 R160 crops, five whole-source folds, seed 17,
fixed epoch 30, confidence 0.5, ignore-aware mask match 0.5 and unchanged evaluator.
Targets reuse the exact hash-verified Pillow 9 historical masks, not a new
Pillow 12 rasterization. Alpha-invalid supervision remains IGNORE 255, black
RGB fill and >50% native polygon invalidity rejection. No new augmentation,
preprocessing, loss search, sampling change or final-event access.

Primary: severe recall including missed buildings; report severe omissions and
all matched/unmatched severe false alerts, macro/weighted F1, balanced accuracy,
per-class metrics, matrix with missed column, coverage/missed rate, historical
matched-instance mean/foreground IoU and Dice, geometric IoU grouped by true
damage class, class-aware mask AP and detection calibration. Recompute source,
event and modality results equally for YOLO/new models. Supported major/
destroyed recalls and equal-source macro F1 guard against hiding minority harm.
One seed does not authorize KEEP, adoption or a significance claim.

Audit: all 3,242 image/validity/label/target hashes and supervised polygon pixel
counts; same 20 source/class overlays visually reviewed; each target OOF once;
zero registered source/building/group overlap and zero Laura asset reads.
Historical YOLO raw predictions reproduce its endpoint exactly: macro F1
0.4235798212, severe recall 0.6406869221, severe FN 272, coverage 3173/3242.
The explicit severe-FP total 597 comprises 426 matched safe-building alerts and
171 unmatched alerts; do not substitute this expanded total into an older
matched-only table. Reuse/pin historical checkpoints and raw results; no new
YOLO inference or training.

Preparation software checks:18 new segmentation tests, 16 reused infrastructure/
classifier tests, 5 alpha tests pass. Artificial full five-fold pipeline verifies
saved OOF masks and geometry recomputation and rejects mask tampering; validation
labels cannot alter the trained decoder or epoch. These technical checks do not
establish real pretrained accuracy. New scientific runs, real pretrained
inferences, installations and weight downloads during preparation:0.

Limitations: annotation-centered crops narrow localization in advance. This
does not test independent full-image building discovery. Full-image comparison
would require a shared new YOLO/alternative protocol. The common evaluation
is direct, but encoder-frozen decoder training versus historical full YOLO
training compares these systems/recipes, not maximum fully fine-tuned capacity.
8-connected semantic components can merge touching buildings. R160 features
are coarse, especially against LingBot's nominal 512. Source holdout is not
uniform event holdout; generic pretraining overlap is unknown. MobileNet without
localization is excluded from this direct endpoint table. Historical decisions
and shadow execution locks remain unchanged.

Next manual scope: three spatial extractions and 15 decoder trainings/fixed
evaluations, 450 decoder epochs, one command per model. Individual typed consent
is still required for isolated four-package installation (`INSTALAR`) and each
specific pinned licensed weight download (`DESCARGAR`). Actual timm architecture
and strict real-weight spatial checks occur before scientific extraction.
No assistant scientific execution, automatic next model, partial retry/resume,
extra seed/model/augmentation or remote/Git/deployment action. All caches,
weights, masks, checkpoints, logs and results remain ignored/local.


## UAV-NATIVE-INSTANCE-R160-S17 — native pretrained model screen prepared — 2026-10-03

**YOLO26n-seg / YOLO11n-seg: PENDING. RTMDet-Ins-Tiny: BLOCKED for technical
feasibility, not a measured performance rejection.** Miguel explicitly requested
preparation of these three model experiments. Public official-documentation
reads were separately approved. No scientific training/inference, acquisition,
installation, timing epoch, final-event access or Git operation is authorized.

Prospective protocol: `docs/preprocessing/uav_native_instance_screen_seed17.md`;
config: `configs/uav_native_instance_screen_seed17.json`. Full native-model
adaptation to the same four damage classes, preserving compatible pretrained
backbone/mask weights. This differs from the previous frozen-encoder decoder
comparison; previous scientific results, decisions and consumed scopes remain.

Same 3,242 R160 crops, five complete-source folds, original polygon/zero context,
UAV-P01 black fill/IGNORE 255 and strictly >50% invalid-polygon rejection;
no augmentation or preprocessing change. CPU/fp32, seed 17, batch 16, 30 epochs,
fixed final epoch 30/confidence 0.50/mask match 0.50. Reuse exact Pillow 9 targets
and five fully verified historical YOLO controls, with no new control inference.
No full-image building discovery or uniform unseen-event claim. Laura sealed;
registered group isolation is checked, unknown pretraining overlap remains.

Separate native YOLO adapter preserves E2ELoss training branches/assignment/
weight schedule and excludes alpha-invalid pixels from instance BCE and new
semantic BCE/Dice. All-valid native loss/gradient parity, zero invalid-logit
gradients, four-class transfer, real artificial loader/optimizer integration,
fixed arguments, saved-mask arithmetic and tamper refusal pass. YOLO26 inference
is explicitly end2end=True in pinned Ultralytics 8.4.104; YOLO11 uses NMS with
end2end=False. Timing explicitly skips the final validator, even where val=False
alone would not. No historical scientific source/config implementation changed.

53 relevant software tests pass:21 new native checks, 18 reused segmentation,
9 historical validity integration and 5 alpha checks. Two one-epoch loader tests
use only artificial images/checkpoints in temporary directories; they are not
UAV scientific training or valid duration estimates. Full real-data audit passes:
3,242 RGB/validity/labels and exact targets, each building OOF once, zero
registered source/group overlap and 0 Laura reads. Pin 26 code/environment files
and 12,992 existing reference/input artifacts, plus recomputed control metrics.
Same 20 source/class representative IDs are retained for future model overlays.

Report severe recall/omissions, all severe false alerts, complete F1/class/matrix,
calibration/AP and historical IoU/Dice/coverage/miss metrics by source/event/UAS,
plus loss curves, training time and memory. Keep existing minority/source screen
safeguards. No automatic winner, adoption, threshold tuning or KEEP from seed 17.
Proposed 15 scientific runs/450 epochs include RTMDet conditionally; authorized 0.
Historical YOLO control time 267.5 min is descriptive; candidate time unmeasured.

YOLO official files/full SHA-256 are pinned; real weights/compatibility and timing
remain pending. RTMDet requires an isolated locked environment, CPU operators,
checkpoint/hash/terms, CPU normalization and alpha-Dice/loader/evaluator adapters
before a concrete executable training recipe can be frozen. No RTMDet launcher
is claimed ready. Preserve .venv and reject implicit official recipe downloads.

Versionable changes: new config, protocol, native validity module, preparation/
evaluation module, Python/shell launcher, 21 tests; additive README and this entry.
Local ignored audit/registration, test log/report and three continuity records
are updated. All data, weights, masks, checkpoints and logs remain ignored/local.
No Git mutation, remote publication or deployment.

Next exact authorization: download only the pinned official YOLO26n-seg file
(about 6.41 MiB) and perform its synthetic real-weight compatibility check;
no UAV inference, timing or scientific training. Timing, then five scientific
folds, require separate approvals. Subsequent models/seeds cannot auto-start.


## UAV-NATIVE-INSTANCE-R160-S17 — YOLO26 real-weight check passed — 2026-10-04

Miguel separately authorized only official YOLO26n-seg checkpoint acquisition
and artificial-image compatibility ("si adelante" in reply to that exact scope).
Downloaded 6,719,965 bytes, matching full registered official SHA-256
361fbfabab285c3237700b6bb91d7ecfa602cd945fffda8dbe1242829b71e73f.
Native four-class model retains all 740 compatible state tensors exactly;
104 shape-changing classification/semantic-class state tensors initialize anew
as preregistered. Two zero RGB R160 artificial tensors produce finite outputs.
No random-backbone fallback. Receipt/review remain ignored under
outputs/local_context/uav_native_instance_screen_seed17/.

Technical check PASS; scientific YOLO26/YOLO11 decisions remain PENDING and
RTMDet remains BLOCKED by technical feasibility. Synthetic compatibility is not
UAV quality evidence. Prior 53 software tests apply to unchanged source/config;
new checkpoint check passed. No UAV inference, scientific training, timing epoch,
installation, split/preprocessing change or final-event source reads. Registered
reference/code/input hashes preserved; Laura remains sealed. Only one official
weight downloaded, stored in an ignored path; no binary staged/tracked.

Authorization consumed and every further execution/acquisition gate closed.
Changed versionable records: native protocol progress and this registry entry;
three ignored continuity records plus local checkpoint/acquisition/check/log/
review artifacts. Historical records/results and current methodology preserved.
No Git mutation, remote modification, publication or deployment.

Next exact authorization: one YOLO26n-seg technical timing epoch using only the
first fold's2,254 TRAIN crops, CPU/batch 16/seed 17, validator/final inference
suppressed and no accuracy comparison. Projection excludes validation/final
inference. Miguel reviews measured time/memory before separately authorizing
five scientific folds. No next model/seed/install/download is implied.


## UAV-NATIVE-INSTANCE-R160-S17 — YOLO26 technical timing completed — 2026-10-04

Miguel explicitly authorized exactly one technical epoch with first-fold TRAIN
2254 R160 crops ("si" replying to that concrete measurement scope). Completed
141/141 batches, 260.223067 seconds, sampled peak process RSS 747913216 bytes
(747.9 MB), AdamW/CPU 4 threads/batch 16/seed 17; native compatible transfer PASS.
Validator/final inference suppressed, quality metrics not consumed. One timing
epoch is not a scientific fold or model-selection result. YOLO26/YOLO11 PENDING;
RTMDet BLOCKED as before. No new evaluation inference or Laura source reads.

First-fold 30-epoch training projection 130.11 minutes. Registered fold train batch
counts 141/167/156/182/167 total 813 per epoch; multiply observed seconds by
30 and 813/141 =>12.5036 hours for five scientific training folds. This cold-start
extrapolation includes startup/checkpoint overhead repeatedly in arithmetic;
later epochs may be faster. Validation/final inference, changing background
load and thermal behavior remain unmeasured. No guaranteed overall duration
or automatic wall-time cutoff; no comparison of accuracy or scientific winner.

Receipt/review/artifacts remain ignored under local_context/
uav_native_instance_screen_seed17/. Timing authorization consumed; all new
execution gates closed. Original 53 code tests apply to unchanged executable/
config; official-checkpoint check and real technical epoch PASS. Original
registration/reference/input hashes rechecked; frozen targets and source/group
isolation preserved. No dataset/split/preprocessing changes, scientific folds,
installation/download, other model/seed, Git mutation, publishing or deployment.
Local timing checkpoints/caches/logs are not staged/tracked.

Changed versionable records: native protocol progress and this registry entry.
Three ignored continuity records and local timing receipts/artifacts, authorization,
English/Spanish review and validation updated. Historical results preserved.
Next exact authorization: assistant execution of five fresh YOLO26n-seg seed 17
scientific folds, 30 epochs each (150 total), registered R160/alpha/no augmentation,
fixed epoch 30/confidence 0.50 and all original metrics/minority safeguards.
Estimated 12.5 h training plus unmeasured validation/final inference; no automatic
cutoff, other model/seed, install/download, retry/resume or final-event access.
The five-fold scientific action is NOT yet authorized.


## UAV-YOLO26-SINGLE-KENNEDY-R160-S17 — one manual paired training prepared — 2026-10-04

Explicit owner correction:"por que cinco entrenamientos? vamos a hacer 1
entrenamiento para compararlo con yolonano 8, dame el codigo para que lo ejecute
en mi terminal". Supersede the five-fold proposal for this requested block;
authorize preparation and exactly one manual YOLO26n-seg training/evaluation.
Assistant scientific execution remains false. Scientific decision PENDING.

Choose first previously registered fold, also timed earlier, before new model
outcomes and not by reference accuracy:2254 TRAIN, 988 Kennedy Green VALIDATION.
Reuse cached YOLOv8n control for the exact same 988 cases/seed 17/epoch 30/conf 0.50,
never its pooled 3242-case score. This explicitly reduces coverage to one source
and seed; no five-fold/uniform-event/full-image or definitive architecture claim.
Validation counts 365/403/196/24. Other sources remain training/reference history;
Laura remains sealed. Source/building/group/duplicate and exact Pillow 9 target
boundaries remain; no split reconstruction or preprocessing change.

Same native four-class full adaptation from official verified weights, R160,
alpha>0/black invalid fill/IGNORE 255/strictly>50% rejection, no augmentation,
CPU 4 threads/batch 16/workers 0/AdamW/seed 17,30 fixed epochs, final epoch 30,
confidence 0.50/IoU match 0.50. Native YOLO26 end2end head and masked instance/
semantic losses retained. Timing checkpoint not reused. All original metrics/
severe/minority safeguards remain diagnostics; no automatic winner or KEEP.

New isolated driver avoids the historical DFL CSV assumption:YOLO26 reports
native box/seg/cls/l1/sem losses; all are read/plotted with train/validation.
Original native parent source/config and weight/timing receipts unchanged.
11 tests PASS:single-call fit, exact manual scope, same-fold reference subset,
isolation, mask/metric recomputation and tamper refusal, completion reuse,
interruption without retry/inference, state preservation, native CSV schema
and a real trainer/validator/checkpoint/plot integration on ONLY artificial
images/alpha/labels/random architecture weights in temporary directories.
No scientific UAV training/inference during preparation.

Full preparation PASS:34 source/receipt pins, exact 988 paired reference IDs,
2254 train cases, zero registered source/group overlap, 0 Laura reads. Same 4
representative IDs retained. Original YOLOv8 raw masks were not archived:
reuse original scalar mask evidence, disclose missing paired boundary visuals;
no invented mask or extra YOLOv8 inference. New raw masks/metrics/checkpoints/
plots/time/memory remain ignored/local for future independent verification.

Cost:first-fold 30-epoch training projection 130.11 min (~2 h 10 min), from 260.223 s
technical epoch; startup extrapolation uncertain and validation/final inference
extra. No wall-time cutoff or implicit extra run. New config/Python/shell/tests/
protocol; additive README/UAV registry and parent-proposal progress note; three
ignored continuity records/audits/reference/registration/report/validation.
No data/weights/binaries staged or tracked, install/download, Git mutation,
remote publication or deployment.

Next ALREADY AUTHORIZED action:Miguel runs
bash scripts/run_uav_yolo26_single.sh once in Terminal and reviews resultado_es.md.
No further confirmation is required for this exact manual run. Partial failure
requires review; complete verified reruns display cached results only. Another
model/fold/seed, retry/resume, install/download, scientific adoption or final-event
access requires separate explicit authorization after reviewing this result.


## UAV-YOLO26-SINGLE-KENNEDY-R160-S17 — completed and reviewed — 2026-10-04


Execution `COMPLETED_REVIEWED`: one YOLO26n-seg training, 30 epochs/checkpoints
and one fixed evaluation on the registered 988 Kennedy Green cases. No other
fold, model or seed started. Historical YOLOv8n-seg predictions for these exact
IDs are reused. The manual scope is consumed; all new execution gates are closed.
Formal decision remains `PENDING`; recommendation: retain the historical YOLOv8
reference for this comparison, without adopting YOLO26 from this result.

| Metric | YOLOv8n-seg | YOLO26n-seg | Candidate minus reference |
|---|---:|---:|---:|
| Macro F1 | 0.296081 | 0.295429 | -0.000651 |
| Weighted F1 | 0.341202 | 0.360816 | +0.019613 |
| Balanced accuracy | 0.466214 | 0.396715 | -0.069500 |
| Combined major/destroyed recall | 0.681818 | 0.568182 | -0.113636 |
| Building coverage | 0.979757 | 0.923077 | -0.056680 |
| Missed-building rate | 0.020243 | 0.076923 | +0.056680 |
| Mean foreground/background IoU | 0.575533 | 0.536921 | -0.038613 |
| Foreground IoU | 0.811073 | 0.757582 | -0.053491 |
| Dice | 0.884074 | 0.828851 | -0.055223 |
| Dangerous severe misses | 70 | 95 | +25 |
| Total false severe alerts | 310 | 151 | -159 |
| Unmatched buildings | 20 | 76 | +56 |
| Mask mAP50:95 | 0.203632 | 0.196394 | -0.007238 |
| Detection calibration ECE | 0.478815 | 0.485537 | +0.006722 |

| True class | Support | YOLOv8 precision / recall / F1 | YOLO26 precision / recall / F1 |
|---|---:|---|---|
| no damage | 365 | 0.497317 / 0.761644 / 0.601732 | 0.532348 / 0.789041 / 0.635762 |
| minor damage | 403 | 0.400000 / 0.079404 / 0.132505 | 0.442308 / 0.114144 / 0.181460 |
| major damage | 196 | 0.273438 / 0.357143 / 0.309735 | 0.378947 / 0.183673 / 0.247423 |
| destroyed | 24 | 0.078431 / 0.666667 / 0.140351 | 0.066298 / 0.500000 / 0.117073 |

Three of four frozen safeguards fail: severe recall does not improve, dangerous
misses increase, and both supported exact major/destroyed class cells lose more
than 0.05 recall. The macro F1 floor passes (delta -0.00065129), which does not
compensate for those failures. Among 220 severe buildings, YOLO26 recovers 17
misses and loses 42 detections compared with YOLOv8; net 25 additional severe
misses. Coverage recovers 17 and loses 73 buildings, net 56 additional misses.
False severe alerts fall 310 to 151, including matched safe-building alerts
238 to 149 and unmatched severe alerts 72 to 2. This is a recall/alert tradeoff.

Independent review PASS: all 1,032 result artifacts and 34 source pins, original
input/reference registration, 988 cached masks reconstructed into all metrics,
exact historical paired reference, separate plain-Python matrix/classification/
geometry/severe arithmetic, all 30 native CSV epochs and checkpoints, resolved
training arguments, closed consumed scope and source/group isolation. No new
model load, training, inference, external access or final-event asset read.
Unchanged executable sources retain the 11 preparation tests; artifact/metric
checks provide the relevant post-run validation instead of repeating training.

Training wall time including epoch validation: 8,940.975 s (149.02 min, about
2 h 29 min). Epoch validation callbacks sum to 626.909 s (10.45 min), already within
that wall time. Final cached inference/review is additional and its elapsed time
was not recorded separately. Sampled process RSS peak 786,677,760 bytes
(786.7 MB); not whole-machine memory. Training-only projection was not a total
runtime guarantee.

The same four preregistered representative panels and native loss figure were
visually reviewed. The minor/destroyed samples and major-to-destroyed confusion
illustrate class/boundary errors; they are descriptive, not a substitute for the
full population. Historical reference masks remain unavailable for paired visual
boundaries. The original loss figure and results are preserved. Validation
instance loss rises from its epoch 4 minimum 2.47934 to 4.44210 while training
loss reaches 0.45517; validation classification loss rises from epoch 5 minimum
1.07562 to 2.55283 while training loss reaches 0.02627. This pattern suggests
overfitting under this recipe. No earlier checkpoint or threshold is selected.
`val/sem_loss=0` is an uncomputed auxiliary semantic validation term: installed
Proto 26 returns semantic logits only in training. It does not mean zero semantic
error; train/validation total loss sums do not include the same terms.

Limitations remain one source/seed, known development events, R160 annotation-
centered crops, unknown pretraining-corpus overlap and missing reference-mask
visuals. This does not rank architectures generally or open Laura. Local review:
outputs/local_context/uav_yolo26_single_kennedy_seed17/completion_review_20261004/
validation.json and revision_es.md. Original comparison/receipt/checkpoints/masks
remain unchanged. Any additional model, fold, seed, retry/resume, external action,
scientific adoption or final-event access needs separate explicit authorization.


## UAV-YOLO11-SINGLE-KENNEDY-R160-S17 — next one-run manual experiment prepared — 2026-10-04

Miguel explicitly requests the next experiment for his Terminal after the
completed YOLO26 review. Prepare exactly one YOLO11n-seg scientific training and
fixed evaluation, not five folds. Full-model hypothesis: native nano masks may
preserve roof boundaries and severe recall under the same budget. PENDING;
no candidate efficacy results or automatic KEEP/winner. Previous decisions remain.

Same 2254 TRAIN and 988 Kennedy Green VALIDATION (365/403/196/24), seed 17,
R160/RGB255/tight original polygon/zero context, alpha>0/black fill/IGNORE 255,
reject only >50% invalid polygon, no augmentation or rejected preprocessing.
Standard native head/DFL/NMS 0.70, CPU 4 threads/batch 16/workers 0/AdamW, 30 epochs,
fixed final epoch 30/conf 0.50/mask match 0.50. No post-outcome checkpoint/threshold
or split selection. No separate timing training; YOLO11 runtime unmeasured.
Both same-fold YOLOv8 and completed YOLO26 results reused without retraining or
new inference. One source/seed, annotation-centered crops, unknown pretraining
overlap; no full-image/uniform unseen-event/global ranking claim. Laura sealed.

Weights absent. The exact manual command first asks DESCARGAR for the official
v8.4.0 YOLO11n-seg ~5.90 MiB checkpoint (10 MB hard bound, full SHA256 in unchanged
parent config). No actual acquisition/install/external access during preparation.
Certificate verification enabled; explicit scoped consent before download,
size/hash enforced, no automatic retry or overwrite. Artificial real-weight
compatibility and exact compatible transfer run only after manual acquisition,
before the single scientific fit. Assistant science and official-weight checks
remain false. Actual scientific work starts fresh from verified official weights.

16 code tests PASS, including synthetic native trainer/validator/CSV/final epoch/
plot integration, single-fit/completion reuse/interruption, model/fold/manual gate,
source/reference pairing and tamper refusal, cached-mask arithmetic, independent
state preservation and simulated consent/hash/size/retry safeguards. Synthetic
fixtures use only temporary artificial RGB/alpha/labels/random weights and mock
network; not UAV science. Full preparation PASS:41 source/receipt pins, 988 paired
IDs, original frozen inputs/reference, 1032 completed YOLO26 artifacts, no source/
group overlap and 0 Laura reads. Original code/config/weights/results preserved.

Full damage/segmentation metrics, severe/minority safeguards against YOLOv8 and
diagnostic YOLO26 comparison, raw masks, 30 checkpoints, loss curves/time/memory
and same 4 visual samples saved locally. YOLOv8 raw masks unavailable; disclose
that paired visual limit, retain original scalar mask evidence, no fabricated
reference masks. All data/weights/results ignored and untracked.

New config/Python/shell/tests/protocol; additive README/UAV registry and three
ignored operational records plus audit/reference/registration/instructions.
No Git mutation, publishing/deployment or final-event read. Exact next action
already requested: Miguel runs bash scripts/run_uav_yolo11_single.sh once and
enters DESCARGAR if authorizing the first required weight. No additional train
confirmation is needed for the requested one-run scope. Any later model/fold/
seed, retry/resume, external action, scientific adoption or Laura access needs
separate explicit authorization after this result.


## UAV-YOLO11-SINGLE-KENNEDY-R160-S17 — completed and reviewed — 2026-10-06

Execution `COMPLETED_REVIEWED`: one manually launched YOLO11n-seg training,
30 epochs/checkpoints and one fixed evaluation on the registered 988 Kennedy
Green cases. The exact same-fold historical YOLOv8 and completed YOLO26 results
are reused. Manual scope is consumed; new execution gates are closed. Formal
scientific decision remains `PENDING`. Recommendation: retain YOLOv8n-seg as
reference on this source/seed; the result does not justify adopting YOLO11.

| Metric | YOLOv8n-seg | YOLO26n-seg | YOLO11n-seg |
|---|---:|---:|---:|
| Macro F1 | 0.296081 | 0.295429 | 0.261256 |
| Weighted F1 | 0.341202 | 0.360816 | 0.322529 |
| Balanced accuracy | 0.466214 | 0.396715 | 0.416172 |
| Combined major/destroyed recall | 0.681818 | 0.568182 | 0.600000 |
| Building coverage | 0.979757 | 0.923077 | 0.979757 |
| Missed-building rate | 0.020243 | 0.076923 | 0.020243 |
| Mean foreground/background IoU | 0.575533 | 0.536921 | 0.568382 |
| Foreground IoU | 0.811073 | 0.757582 | 0.808184 |
| Dice | 0.884074 | 0.828851 | 0.882503 |
| Dangerous severe misses | 70 | 95 | 88 |
| Total false severe alerts | 310 | 151 | 254 |
| Unmatched buildings | 20 | 76 | 20 |
| Mask mAP50:95 | 0.203632 | 0.196394 | 0.177682 |
| Detection calibration ECE | 0.478815 | 0.485537 | 0.509466 |

| True class | Support | YOLOv8n-seg precision / recall / F1 | YOLO26n-seg precision / recall / F1 | YOLO11n-seg precision / recall / F1 |
|---|---:|---:|---:|---:|
| no damage | 365 | 0.497317 / 0.761644 / 0.601732 | 0.532348 / 0.789041 / 0.635762 | 0.463696 / 0.769863 / 0.578785 |
| minor damage | 403 | 0.400000 / 0.079404 / 0.132505 | 0.442308 / 0.114144 / 0.181460 | 0.365854 / 0.111663 / 0.171103 |
| major damage | 196 | 0.273438 / 0.357143 / 0.309735 | 0.378947 / 0.183673 / 0.247423 | 0.215278 / 0.158163 / 0.182353 |
| destroyed | 24 | 0.078431 / 0.666667 / 0.140351 | 0.066298 / 0.500000 / 0.117073 | 0.061983 / 0.625000 / 0.112782 |

| True class | YOLO11 foreground IoU |
|---|---:|
| no damage | 0.818613 |
| minor damage | 0.814359 |
| major damage | 0.789581 |
| destroyed | 0.697809 |

YOLO11 confusion matrix, including missing matches:

| True / predicted | no damage | minor damage | major damage | destroyed | missed |
|---|---:|---:|---:|---:|---:|
| no damage | 281 | 34 | 28 | 17 | 5 |
| minor damage | 217 | 45 | 37 | 96 | 8 |
| major damage | 61 | 16 | 31 | 82 | 6 |
| destroyed | 0 | 4 | 4 | 15 | 1 |

All four frozen safeguards against YOLOv8 fail: severe recall does not improve,
dangerous misses increase, macro F1 falls more than 0.01 (-0.03482496), and the
supported major-damage class loses more than 0.05 recall (-0.19897959). Destroyed
recall delta -0.04166667 is within that cell's floor but does not rescue the joint
requirement. Exact major classifications decline 70/196 to 31/196; destroyed
16/24 to 15/24. Combined severe detection counts either severe class as a severe
alert, hence 150/220 to 132/220. These are different classification endpoints.

Paired raw-prediction transitions: YOLO11 recovers 11 severe misses from YOLOv8
but loses 29 detections, net 18 additional dangerous omissions. Both match 968
buildings, but YOLO11 recovers 17 and loses 17 different matches. False severe
alerts fall 310 to 254 (178 matched safe buildings plus 76 unmatched alerts for
YOLO11). Compared with YOLO26, YOLO11 recovers 25 severe misses and loses 18,
net seven fewer dangerous omissions; false severe alerts rise 151 to 254.
YOLO11 improves mask geometry and coverage versus YOLO26, but its macro F1 is
lower. The diagnostic YOLO26 safeguards pass three of four; macro F1 floor fails.
This is a tradeoff, not dominance over either reference on every endpoint.

Independent result review PASS: 1,033 artifact hashes, 41 source/receipt pins,
original input/reference registration, 988 saved masks reconstructed into all
metrics, exact paired reference IDs, separate plain-Python classification,
confusion/geometry/severe arithmetic for all three models, both safeguard sets,
30 native CSV epochs/checkpoints and resolved training arguments. Source and
group overlap is zero; Laura asset reads remain zero. No new model load,
training, inference or external access during review. Unchanged executable
sources retain the 16 preparation tests; post-run checks validate the actual
artifacts and metrics instead of repeating training.

The owner's explicit DESCARGAR download receipt verifies the official pinned
weight, 6,182,636 bytes. Compatible transfer: 510 exact tensors, with 51 documented
classification-head shape changes for four classes; no random backbone fallback.
This completed download/check permission does not authorize another acquisition.

YOLO11 training wall time including epoch validation is 5,464.313 s (91.07 min,
about 1 h 31 min). Epoch validation callbacks sum to 555.083 s (9.25 min), already
included. Separately unlogged final inference is additional. Sampled process
RSS peak is 701,644,800 bytes (701.6 MB), not whole-machine memory.

The four preregistered representative panels and native loss plot were visually
reviewed. The minor example is classified as destroyed; the major example also
uses the destroyed class. Boundary discrepancies and correct no-damage/destroyed
examples are descriptive only. Historical YOLOv8 raw masks were not archived,
so paired visual boundary comparison with that reference remains unavailable.
Validation instance loss rises from its epoch 4 minimum 2.46554 to 5.60804 while
training reaches 0.23953; validation classification loss rises from epoch 5
minimum 1.11435 to 2.19968 while training reaches 0.06039. This suggests overfitting
under the fixed recipe, without selecting an earlier checkpoint or threshold.
The standard YOLO11 head has no auxiliary semantic loss; logged semantic zeros
are uncomputed terms, not perfect accuracy, and excluded from the plotted sum.

Calibration is diagnostic detection confidence versus a class-correct mask match,
not four-class probability calibration: YOLO11 Brier 0.488788 and ECE 0.509466.
Source/event/modality slices coincide with Kennedy Green/Hurricane Ian/UAS;
these are not independent additional populations. All registered metrics and
per-class IoU are preserved in the ignored result JSON.

Limits: one source/seed, known development events, R160 annotation-centered crops,
architecture-specific native losses/heads, unknown pretraining overlap and missing
historical reference-mask visuals. This is a fixed-budget system comparison,
not a general architecture ranking, full-image discovery or final-event evaluation.
Validation confidence: share with caveats. No automatic KEEP/REJECT or method
change. Original code/config/checkpoints/masks/results are preserved. No new
Git operation, publication or deployment. Local review:
outputs/local_context/uav_yolo11_single_kennedy_seed17/completion_review_20261006/
validation.json and revision_es.md. Any extra model, fold, seed, retry/resume,
external action, scientific adoption or Laura access requires separate explicit
authorization. The next already authorized action is to review this completed
comparison; no additional experiment starts automatically.


## UAV-HYBRID-SINGLE-KENNEDY-R160-S17 — hybrid preparation — 2026-10-06

Miguel requested YOLOv8 segmentation → MobileNet classifier and YOLOv8
segmentation → DINOv3-S classifier. Formal decision **PENDING**. Preparation
only; each scientific manual stage requires explicit separate Terminal consent.
No new scientific training/UAV inference, weight download or installation.
Official public documentation reads were separately authorized.

New protocol: `docs/preprocessing/uav_hybrid_single_kennedy_seed17.md`.
Two frozen pretrained encoders (MobileNetV3 Small ImageNet1K V1 / DINOv3 ViT-S/16
LVD-1689M) with the same newly trained linear-head recipe. Shared frozen existing
Kennedy YOLOv8 checkpoint; planned one 3,242-input prediction/cache pass and two
30-epoch head trainings, no YOLO retraining. Same 2,254 TRAIN / 988 VALIDATION,
seed 17/final epoch 30, localization confidence 0.50/mask match 0.50. Both weight
files/vendor already local and hash-verified; no automatic acquisition.

Hypotheses: localized roof RGB plus lightweight supervised texture features or
self-supervised patch features may improve severe-damage classification against
the same-source historical YOLO head. Shared predicted-mask bounding-box recrop
preserves RGB exterior, aspect ratio and alpha policy; bilinear fit-inside 160,
nearest validity, black padding/reset invalid pixels. No GT crop/fallback at
prediction, annotation-exterior masking, augmentation, auto-contrast or denoising.
Historical rejected steps remain rejected; this new predicted-ROI candidate is
not automatically KEEP. Comparison with YOLO changes both classifier and recrop,
so it does not separately identify their causal contributions.

TRAIN-only annotation association selects one first-ranked confidence>=0.50 /
ignore-mask-IoU>=0.50 proposal per building; no match means excluded classifier
TRAIN input, with event/source/minority attrition recorded. These are in-sample
TRAIN predictions, not cross-fitted. Attrition/real-weight forward compatibility
and shared YOLO reinference parity remain PENDING until the consented stages.
Reconstructed validation mask metrics and confusion must reproduce the unchanged
historical endpoint before any classifier starts; mismatch stops for review.
All 988 validation buildings, including misses and extra severe alerts, count.
Damage argmax never changes the original YOLO localization threshold/geometry.

Metrics: severe recall/FN/FP (matched-safe + unmatched), macro/weighted F1,
balanced accuracy, per-class scores/confusion+misses, event/source/UAS,
IoU/foreground/per-true-class IoU/Dice/coverage/missed rate/AP and detection
calibration. Softmax ECE/Brier/NLL reported separately on matched detected
buildings with explicit excluded misses/denominator. Same four representatives,
shared YOLO/predicted classifier inputs and both hybrid outputs; head losses,
extraction/training/evaluation runtime and peak RSS saved. Original frozen
severe/minority safeguards against same-source YOLO; no automatic winner/KEEP.

Preparation PASS:20 new hybrid+18 common segmentation+5 alpha tests (43 total),
including artificial full-head flow, frozen real random-architecture shapes,
GT-free prediction, TRAIN-only matching, validation-label-independent fit,
miss/FP/calibration accounting, mask/probability reconstruction/tamper detection,
manual consent/cancellation, partial-run gating, offline requests and continuity.
Full 3,242 development input/exact-Pillow 9-target checks; zero registered source/
group overlap and zero Laura asset reads.728 source/weight and 12,990 input/reference
hash pins. Tests demonstrate software behavior, not hybrid scientific efficacy.

Limitations: one development source/seed; annotation-centered crops, not complete
image discovery; frozen heads, not maximum full-fine-tuning performance; additional
ROI resampling, TRAIN/held-out proposal-quality shift, unknown pretraining overlap.
Scientific results, decisions and source boundaries from previous experiments are
preserved. Hurricane Laura remains sealed.

Changed versionable files: new config, experiment/Python/shell launchers, tests,
protocol; additive README and this registry. Three ignored continuity records
plus ignored preparation evidence updated; advisor-call note untouched. All
masks/features/weights/checkpoints/figures/logs remain ignored/local. No Git
mutation, remote change, publishing or deployment. Next action: Miguel reviews
the protocol and individually consents to the manual segment/mobilenet/dinov3
stage. No scientific stage is preapproved by this preparation; no automatic
next stage, extra model/fold/seed, retry/resume, adoption or external action.


### UAV-HYBRID-SINGLE-KENNEDY-R160-S17 — checkpoint loader repair — 2026-10-06

First manual shared-segmentation attempt failed before generating any mask or
performing any forward/training: a script-mode checkpoint references local
`yolov8_uav_validity.ValiditySegmentationModel`, but the launcher imports the
same source under `scripts.yolov8_uav_validity`. Scoped historical namespace
compatibility fixes loading without changing checkpoint, architecture, data,
alpha policy, split, threshold, classifier recipe or scientific decision PENDING.
No dependency installation/download or YOLO retraining is needed or performed.

27 hybrid tests pass, including historical pickle deserialization/restoration,
checkpoint hash and installer rejection, cancel preserving failed state,
explicit retry consent preserving original evidence and rejection of nonempty
scientific partial output/tampered receipt. Actual pinned checkpoint read once
with every model forward disabled: zero scientific inference/training/retry.
All original 12990 input/reference hashes and unchanged source/package/weight
hashes verify; the local validity adapter matches the existing native-control
source pin. Technical registration revision changes only the two repaired modules
and adds that unchanged adapter; original registration/post-failure state saved
under ignored loader_repair_20261006. No Laura asset access or leakage changes.

State remains PARTIAL_REQUIRES_REVIEW with original stage consent consumed and
both classifiers unstarted. Concrete recovery command `retry-segment` requires
new human Terminal consent REINTENTAR_SEGMENTACION before preserving the original
failed log/consent/status/empty folder in an ignored archive and starting one
new segmentation attempt. No automatic retry/unlock, classifier or next stage.
Original failure evidence stays untouched until that separate consent.

Changed experiment module, Python launcher, tests, protocol, README and this
additive registry record; ignored review/registration/three continuity records.
No generated binaries/data/credentials added to versionable files; no Git/remote,
publishing/deployment. Same scientific limitations/decisions and prior results.
Next: Miguel explicitly authorizes the one reviewed manual retry, if desired.
Any other retry/resume/model/fold/seed/external/adoption/final-event action remains
separately gated. New scientific reinference parity and TRAIN attrition pending.


### UAV-HYBRID-SINGLE-KENNEDY-R160-S17 — source-path repair — 2026-10-06

The separately consented second manual attempt (14:55–14:58) loaded the
checkpoint and executed YOLO, then failed at `YOLO returned repeated/unknown
image` before saving any mask. Ultralytics 8.4.104 converts Python filename lists
to PIL arrays, loses names during EXIF transpose and uses the whole list as one
batch despite batch 16. Installed code implies 3,242 inference inputs before the
first yielded result; no saved counter verifies that count. Do not report zero
inference for this attempt. Verified: zero saved masks and zero classifier/YOLO
training. Both classifier stages remain unstarted; decision **PENDING**.

Technical input repair uses local `.txt` path lists and checks the actual file
loader's mode/batch 16/unique full path coverage before prediction. Separate
TRAIN/VALIDATION calls on the same checkpoint preserve historical validation
batch boundaries; each 3,242 case is predicted once into the shared cache.
Persisted records follow manifest order by sample ID despite loader sorting.
Unknown/repeated/missing results stop; errors now remain in the stage log.
No scientific configuration, weight, split, alpha policy, threshold, crop/head
recipe, prior metric or scientific decision changed.

36 hybrid tests and Python/shell syntax PASS. New regression evidence includes
the reproduced installed-loader bug; real random-parameter four-class YOLOv8
prediction on 17 artificial PNGs, correct paths/batches 16+1; spaces/Unicode/same
basenames across folders; full 8-case artificial mask-cache/evaluation
reconstruction with reversed manifest order; source/result/overwrite/preflight
guards; explicit retry consent and immutable first/second failure evidence;
exception logging. No pretrained checkpoint load, real UAV inference, scientific
training, download, installation or Laura asset access during this repair.
Synthetic software verification is not evidence of classifier effectiveness.

All 12,990 original input/reference hashes and unchanged source/library/weight
hashes verify.729 source/weight pins remain, exactly two implementation modules
revised. Prior registration and second-failure state retained in ignored
source_path_repair_20261006; first failure remains archived, second empty stage/
consent/status/log remain intact. Historical 988 validation paths match the
registered inputs; source/building/equivalent/duplicate overlap audit remains
PASS. Reinference parity/minority proposal attrition remain pending.

New source_path_failure_review.json pins this second failure and first archive.
State remains PARTIAL_REQUIRES_REVIEW, segment authorization consumed, retry
unauthorized and assistant scientific execution false. Only Miguel's new typed
REINTENTAR_SEGMENTACION in `retry-segment` may preserve this second attempt in
its separate archive and repeat one 3,242-case inference attempt. Declining,
changed evidence, any saved mask or another consumed recovery blocks execution.
The first zero-work loader review cannot authorize this new retry. No automatic
scientific stage, resume, classifier, extra fold/seed/model or external action.

Changed module, Python launcher, tests, protocol, README and additive registry;
three ignored continuity records and local registration/repair/review evidence.
No versionable generated/private/binary/credential artifacts added; advisor note
and unrelated work preserved. Zero Git mutation/remote/publication/deployment.
Next exact authorization: the newly reviewed human retry above. Every later
interruption, scientific adoption and final-event action still needs its own
review and explicit permission.


### UAV-HYBRID-SINGLE-KENNEDY-R160-S17 — shared segmentation reviewed — 2026-10-06

Miguel's separately consented retry completed 16:24–16:26. All 3,242 saved mask/
proposal files and completion/source/input/reference hashes verify; original
config/checkpoint, batch 16 and role-separated prediction calls preserved. Zero
new YOLO training; runtime 75.253568 s before completion-verification overhead.
Both classifiers unstarted; formal decision **PENDING**.

Independent offline mask/association/metric reconstruction PASS with every model
constructor/forward blocked. All 988 validation pooled/source/event/UAS metric
groups, per-class metrics/confusion, AP, calibration and diagnostic thresholds
exactly equal the historical control. All 3,024 validation proposals retain
class/confidence/mask statistics. Native-box `box_iou` differs by definition:
historical floating YOLO box versus the shared evaluator's mask bounding box.
Native-box parity is not claimed; registered comparison/coverage/AP use masks.
Records have different auxiliary schemas and are not byte-identical.

Matched 968/missed 20; coverage 0.979757085; macro F1 0.296080542;
weighted F1 0.341202435; balanced accuracy 0.466214456; severe recall 0.681818182;
severe FN 70/total severe FP 310; ignore mean IoU 0.575533088;
foreground IoU 0.811073471; Dice 0.884073786; maskAP50 0.344831220 and
AP50:95 0.203632348. These are the reproduced YOLO baseline, not hybrid results.

All 2,254 TRAIN buildings have qualifying proposals: no damage 1155, minor 562,
major 264, destroyed 273, zero excluded in all 16 event/source/class cells. The
single Idalia destroyed building is retained, but minority scarcity and
in-sample TRAIN proposals remain limitations. Four preregistered overlays plus
their actual predicted inputs visually reviewed; roof/context/aspect/alpha
behavior coherent, remaining classification errors visible. No GT input crop,
fallback, threshold/recipe change, classifier fit or scientific adoption.

Both earlier failure archives verify. State PREPARED_REMAINING_STAGES, segment
completed/consent consumed; all new permissions closed and assistant scientific
execution false. MobileNet state gate PASS. Next exact authorization: Miguel
types EJECUTAR_MOBILENET in `bash scripts/run_uav_hybrid_single.sh mobilenet` for
one frozen MobileNet extraction +one 30-epoch seed 17 linear head and fixed 988-case
evaluation. Review its result before separately consenting to DINOv3. No
automatic classifier/next stage or repeated segmentation. Classifier real-weight
compatibility, efficacy and runtime remain pending; one-source/seed limits stay.

Review-only assistant work: zero new model loads/real inference/training,
downloads/installations, Laura reads or Git/remote/publishing/deployment. All
registered input/source/group/duplicate controls unchanged; prior 36 software
tests apply to unchanged code. New verification is saved-artifact reconstruction
and visual review. Changed README/protocol/additive registry; three ignored
continuity files and ignored completion-review evidence. No generated/private/
binary/credential versionable files added; advisor note/unrelated work preserved.


### UAV-HYBRID-SINGLE-KENNEDY-R160-S17 — direct manual commands — 2026-10-06

Miguel explicitly requested “haz que no tenga que escribir ninguna autorizacion”.
This latest instruction replaces the typed-confirmation interface for the
prepared hybrid experiment. Named `mobilenet`/`dinov3` commands start directly
without `input()`, TTY requirement, confirmation word or second approval. Launch
receipts record this preference and timestamp; only the selected stage runs.
No classifier started during this implementation. Scientific decision PENDING.

Completed results still verify without retraining. Partial/running/consumed stages,
changed artifacts, duplicate receipts and unreviewed retries remain blocked.
Reviewed retries preserve their evidence without a typed confirmation; no new
partial retry unlocked. File lock, branch/candidate checks, offline local weights,
Laura isolation and manual-only/no automatic stage transition remain intact.

Effective `MANUAL_COMMAND_NO_CONFIRMATION` policy in ignored candidate state
records the exact request and fixed scientific config hash. Original approval
fields in frozen config/older records are preparation history, superseded only
for this interface by the explicit later instruction. Config, existing completed
segmentation receipt/results, all 12,990 input/reference pins and unchanged source/
weight pins verify;729 source pins, only Python launcher revised. No data/alpha/
split/threshold/crop/head/epoch/seed/metric or scientific decision change.

39 hybrid tests plus Python/shell syntax PASS. Tests cover both named CLI paths
without input, noninteractive launch/preference receipts/overwrite protection,
completed-only verification, partial/consumed/tamper/network/mask/alpha/head
guards, and reviewed retry archival without prompting. Artificial software
verification only; real classifier compatibility/performance/runtime pending.
New scientific UAV inference/training, weight loads/downloads/installations,
Laura reads and Git/remote/publication/deployment:0.

Changed launcher/tests/README/protocol/additive registry; three ignored continuity
records and ignored command_launch_policy_20261006 evidence. Original registration/
state preserved, segmentation evidence unchanged. No generated/private/binary/
credential versionable additions. Next: direct manual MobileNet command; review
its result, then direct DINOv3 command. No further confirmation words required.


### UAV-HYBRID-SINGLE-KENNEDY-R160-S17 — MobileNet completed and reviewed — 2026-10-06

Miguel's direct command (no typed confirmation) completed 18:58–18:59: one frozen
MobileNetV3 Small extraction and one 30-epoch seed 17 linear head, fixed epoch 30.
All 2,254 TRAIN inputs and 3,024 validation proposals retained; same 988 Kennedy/
Hurricane Ian/UAS targets, same shared masks, confidence 0.50 and mask IoU 0.50.
Formal decision **PENDING**. Three of four safeguards fail; retain YOLO as the
reference for this source/seed, no pipeline adoption. DINO remains unstarted.

| Metric | YOLO | YOLO → MobileNet |
|---|---:|---:|
| Macro F1 | 0.29608054 | 0.36834053 |
| Weighted F1 | 0.34120244 | 0.43359475 |
| Balanced accuracy | 0.46621446 | 0.42631185 |
| Severe recall | 0.68181818 | 0.40000000 |
| Severe FN | 70 | 132 |
| Severe false alerts | 310 | 99 |
| Building coverage | 0.97975709 | 0.97975709 |
| Ignore-aware mean IoU | 0.57553309 | 0.57553309 |
| Foreground mean IoU | 0.81107347 | 0.81107347 |
| Dice | 0.88407379 | 0.88407379 |

Severe detected 88/220 versus 150/220; total severe false alerts 99=68 matched safe
buildings+31 unmatched detections, versus 310=238+72. Major recall 0.28061224
versus 0.35714286 (support 196); destroyed recall 0.29166667 versus 0.66666667
(support 24). Both supported minority severe cells breach the 0.05 allowed-drop
floor. Severe-recall improvement and severe-FN non-increase also fail; macro F1
floor passes. Per-class F1 gains do not imply better severe sensitivity. All
TRAIN source/class cells retain their usable inputs; no oracle fallback.
Class-dependent mask AP50/50:95 is 0.24567519/0.14482811; geometry and coverage
remain identical. Full class precision/recall/F1, confusion, event/source/modality,
AP/calibration diagnostics and runtime are saved and independently reconstructed.
Conditional softmax calibration excludes 20 misses (n968): ECE15=0.17381737,
Brier=0.66014145, NLL=1.17855407; do not compare directly to YOLO detection ECE.

Runtime 102.350702 s before completion verification, extraction 98.627073 s,
head/checkpoint logging 1.318639 s, softmax 0.003468 s; peak RSS 318,636,032 bytes.
5278×576 saved features, 3024×4 probabilities, all 30 head checkpoints verify.
Same four representative overlays and loss curve reviewed: TRAIN loss declines
while detected-only validation loss lacks sustained improvement. No early
checkpoint selection, retraining, threshold/balancing/recipe change.

Offline source/input/artifact/association/probability/metric review PASS with
model constructors/forwards forbidden; final head inspected as tensors only.
729 source/weight and 12,990 input/reference pins verify; unchanged split/group
separation PASS and zero Laura asset reads. Code unchanged; prior 39 hybrid
software tests PASS, no new unit tests required for this documentation block.
No scientific training/inference or pretrained-model loading by the assistant.
Local review: uav_hybrid_single_kennedy_seed17/mobilenet_completion_review_20261006.

One source/seed, annotation-centered crops, in-sample TRAIN proposals, frozen
encoders and unknown pretraining overlap preclude unseen-event/model-superiority
claims. Changed README/protocol/additive registry and three ignored continuity
records; artifacts/config/code/registration and advisor note preserved. No
versionable generated/private/weights/binary/credential additions; no Git/remote/
publish/deploy. Next exact manual command: bash scripts/run_uav_hybrid_single.sh
dinov3, without an authorization word. Direct-command gate PASS without launching.
No automatic stage, partial retry, extra scope or final-event access.


### UAV-HYBRID-SINGLE-KENNEDY-R160-S17 — both hybrids completed and reviewed — 2026-10-06

Miguel's direct DINO command completed 20:08–20:09 with one frozen ViT-S/16
extraction and one 30-epoch seed 17 linear head, fixed epoch 30. Both hybrid arms
and shared YOLO localization are completed and independently reviewed. Same 2254
TRAIN/988 Kennedy Hurricane Ian UAS VALIDATION; all 3024 VAL proposals and 2254
TRAIN proposals paired, no class/source exclusions. No remaining prepared stage.
Formal decision **PENDING**, operational reference retained YOLO for this source/
seed; both hybrids fail three of four safeguards. No automatic final model choice.

| Metric | YOLO | YOLO → MobileNet | YOLO → DINOv3-S |
|---|---:|---:|---:|
| Macro F1 | 0.29608054 | 0.36834053 | 0.49066946 |
| Weighted F1 | 0.34120244 | 0.43359475 | 0.47681143 |
| Balanced accuracy | 0.46621446 | 0.42631185 | 0.54604660 |
| Combined severe recall | 0.68181818 | 0.40000000 | 0.58636364 |
| Severe true positives | 150 | 88 | 129 |
| Severe FN | 70 | 132 | 91 |
| Severe false alerts | 310 | 99 | 113 |
| Building coverage | 0.97975709 | 0.97975709 | 0.97975709 |
| Missed-building rate | 0.02024291 | 0.02024291 | 0.02024291 |
| Ignore-aware mean IoU | 0.57553309 | 0.57553309 | 0.57553309 |
| Foreground mean IoU | 0.81107347 | 0.81107347 | 0.81107347 |
| Dice | 0.88407379 | 0.88407379 | 0.88407379 |

DINO produces the highest observed macro/weighted F1 and balanced accuracy under
this frozen recipe; versus YOLO it trades 197 fewer severe false alerts for 21
additional severe misses. Against MobileNet it detects 41 more severe cases with
14 additional false alerts. DINO alerts 113=76 matched safe+37 unmatched; severe
TP 129/220. Paired versus YOLO:106 severe cases detected by both, 44 only YOLO,
23 only DINO, 47 missed by both. Better exact major classification does not imply
better combined severe sensitivity, which accepts major↔destroyed confusions.

DINO class precision/recall/F1: no 0.49152542/0.87397260/0.62919132 (n365),
minor 0.48076923/0.24813896/0.32733224 (n403),
major 0.47441860/0.52040816/0.49635036 (n196),
destroyed 0.48148148/0.54166667/0.50980392 (n24).
Supported major recall improves+0.16326531 but destroyed falls−0.12500000,
breaching the 0.05 floor. Strict severe-recall improvement and severe-FN
non-increase also fail; macro F1 floor passes. MobileNet also fails these three
safeguards. No threshold/priority/checkpoint/balancing/recipe adjustment.

All 988 targets, 20 misses and 131 unmatched eligible proposals retained; all
proposal confidences/mask statistics and per-class IoU equal in three systems.
DINO class-dependent AP50/50:95=0.38714783/0.20712958, versus YOLO
0.34483122/0.20363235. DINO conditional softmax calibration n968, excluding 20
misses: ECE15=0.06979234/Brier=0.54769025/NLL=0.92686470, distinct from YOLO
detection-confidence ECE. Full confusion, source/event/UAS metrics saved.

Stage runtime 57.815033 s before verification; extraction 53.968673 s, head fit/
checkpoint logging 0.891092 s, softmax 0.001583 s, process peak RSS 317,931,520 bytes.
5278×384 cache, 3024×4 probabilities, all 30 heads/final epoch 30 seed 17 metadata
verify. Both encoders now have actual local frozen-weight forward compatibility.
Single-run stage timings are not a repeated latency benchmark. Same four
representative overlays and DINO loss curve reviewed; TRAIN and detected-only
VAL loss decrease, persistent gap remains. No alternate epoch selected.

Offline artifact/population/probability/record/metric review PASS with model
loaders/forwards forbidden; separate independent decision-metric arithmetic PASS
for YOLO and both hybrids, including paired severe-case transitions.729 source/
weight and 12,990 input/reference pins verify. Current split/group separation
PASS and zero Laura asset reads. Code unchanged, previous 39 hybrid tests PASS;
no new unit tests required for this documentation block. No assistant scientific
training/inference/pretrained-model load, download or installation.

Local complete review: uav_hybrid_single_kennedy_seed17/dinov3_completion_review_20261006.
Changed README/protocol/additive registry and three ignored continuity records;
scientific config/code/registration/weights/results and advisor note preserved.
No added versionable generated/private/data/binary/credential files and no Git/
remote/publish/deploy. State COMPLETED_REVIEWED, formal PENDING; no next training/
inference in current scope. One source/seed, annotation-centered crops, in-sample
TRAIN proposals, frozen encoders and unknown pretraining overlap prevent final
unseen-event or full-fine-tuning superiority claims. Retain YOLO and recorded
tradeoffs; any further experiment needs a new concrete scope, no automatic
stage, new seed/fold/model, retry, threshold selection or final-event access.


### UAV-HYBRID-FINETUNE-R160-S17 — full classifier training prepared — 2026-10-06

Miguel corrected the requested training scope: both hybrid classifiers must
train their internal layers as in the previous full-training experiments.
This is a new block; completed Kennedy frozen-feature results, configuration,
code, checkpoints and receipts remain preserved. Scientific decision **PENDING**.
No scientific training or new YOLO inference was performed during preparation.

Hypothesis: updating the entire pretrained classifier on predicted roof pixels
may improve damage classification, especially severe/minority-class recall,
relative to the same paired YOLO damage reference. Prepare two classifiers ×
five whole-source holdouts ×30 epochs, seed 17: ten full trainings, 300 epochs.
Five sources follows the previous complete MobileNet block and is the stated
working assumption pending any different preference. No new seed or augmentation.
All 3,242 development buildings are held out once per model. TRAIN counts before
proposal eligibility are 2254/2665/2481/2900/2668; VAL 988/577/761/342/574.

Reuse completed Kennedy masks. Four new shared localization passes will use each
source fold's original TRAIN-only YOLO epoch 30 checkpoint:12,968 input crops,
no YOLO training. Both classifiers receive identical predicted-mask ROIs, TRAIN
associations, validation proposals and original localization confidences.
TRAIN proposal exclusions are reported by source/event/class; losing a whole
class stops execution. No GT crop fallback. Every VAL target, miss and extra
detection counts. Alpha>0/black invalid RGB/IGNORE 255 and >50% polygon-invalid
rejection remain unchanged; no rejected preprocessing is reintroduced.

Full recipe matches the earlier plain MobileNet training: native MobileNet head
with dropout 0.2, all layers including BatchNorm trainable; DINO ViT-S/16 with
mean patch pooling and Linear 384 → 4, all layers trainable. Original local
pretrained weights are reloaded independently per fold. CPU/fp32/four threads,
batch 16, unweighted cross entropy, AdamW LR 0.0003/WD 0.0001, cosine to 0.000003,
fixed epoch 30, no early stopping or threshold/recipe selection. No cached frozen
features or pixels. Record nonzero backbone gradients and changed backbone
weights. Validation labels affect logging/evaluation only, never model updates.

Report full classification/segmentation/calibration metrics, pooled and
equal-source macro F1, event/source/UAS slices, minority effects, severe recall,
FN and false alerts, plus paired representative overlays and loss curves.
Existing severe-recall/FN/macro-F1/supported-severe-cell safeguards remain.
Pooled classifier comparison appears only after all selected folds finish.
No quantitative efficacy or KEEP claim yet. Frozen Kennedy comparisons must
use new Kennedy rows; the old crop-only full classifier has a different endpoint.
Unfreezing also changes LR and MobileNet head, so this is not an isolated
unfreezing ablation. In-sample TRAIN detector proposals, annotation-centered
upstream crops, one seed and unknown pretraining overlap limit transfer claims.
Laura remains isolated; no unseen-event generalization claim.

Approximately 7 GiB is free. Retain one full final epoch 30 checkpoint per training
and all 30 epoch losses/orders/state hashes/step counts, with gradient/update
evidence. Saving only final model copies changes storage, not training or the
fixed endpoint; earlier epochs cannot be re-evaluated from these artifacts.
No existing checkpoint removed. Space is checked before launch/final save.
Runtime remains unmeasured; the earlier frozen-head timing is not an estimate.

Sixteen synthetic software tests PASS, including actual MobileNet/DINO backbone
gradients/updates, a full artificial-image 30-epoch flow, final checkpoint and
metric reconstruction, validation-selection independence, GT-independent pixels,
alpha handling, fold-specific masks, partial/tamper/storage/network guards and
direct single-stage commands without input prompts. Real preparation with model
constructors/forwards forbidden verifies 740 source/weight and 61,636 input/reference
pins, allfive historical checkpoints and source/group separation. Zero assistant
scientific training/inference/pretrained-model load, Laura reads, downloads or
installations. Evidence remains ignored under uav_hybrid_finetune_seed17.

Changed versionable files: new fine-tuning config, runtime, Python/shell launchers,
tests and protocol; README, this additive registry and frozen-protocol header.
Three ignored continuity records capture the new scope, original frozen handoff
and no-confirmation preference. No versionable data, generated model artifacts,
private material or credentials added; no Git/remote/publish/deploy actions.
Exact next manual command: bash scripts/run_uav_hybrid_finetune.sh segment.
Then review before named mobilenet and dinov3 commands. No authorization word,
automatic next stage, partial retry/resume, model adoption or final-event access.


### UAV-HYBRID-FINETUNE-R160-S17 — explicit overnight sequence prepared — 2026-10-06

Miguel requested all prepared experiments consecutively with one command, to
leave running overnight. This explicitly replaces intermediate human review
with saved-result verification for segment → mobilenet → dinov3 only. Manual
command: `bash scripts/run_uav_hybrid_finetune.sh all`, no typed confirmation.
The shell launcher already keeps the Mac awake with caffeinate for its process;
keep the lid open and connect power. Runtime is unmeasured, not a5–7-hour promise.

Scientific design is unchanged: paired frozen fold-specific YOLO masks, Kennedy
cache reused plus four additional passes, five source folds, original local
pretrained initialization per training, both full classifier backbones/heads,
seed 17, plain R160, batch 16, AdamW 0.0003/cosine, fixed epoch 30. Ten classifier
trainings/300 epochs; no new YOLO training, augmentation, threshold/early-stopping
selection, extra seed/model or final-event evaluation. Decision **PENDING**.
Existing class/source/group/duplicate and alpha safeguards remain unchanged.

One exclusive lock covers the entire sequence. Before launching any scientific
work, check explicit current-scope batch authorization, registered files, storage
and partial-folder/receipt guards, including later classifiers. Recheck sources
before each stage and reconstruct completed results before continuation.
Completed stages are verified, never retrained. An error, mismatch or interrupt
stops later stages, preserves outputs/logs and requires review before any repeat;
no automatic retry/resume. A failed scientific comparison safeguard is reported
without selecting a model or changing the following preregistered training.

Keep joint logs/all.log plus per-stage logs, launch_all.json, batch_status.json
and a final batch_complete.json with duration and all completion-receipt hashes.
Full report remains resultado_es.md. All outputs stay ignored/local.
23 synthetic software tests PASS:16 existing full-training checks plus 7 batch
checks for ordering, no prompts, scope authorization, whole-batch locking,
completed-stage verification, partial-folder rejection, source changes between
stages and stopping/preserving records at each possible failed stage.
Software checks are not scientific convergence or runtime measurements.

Only launcher/test source hashes are refreshed in the unused preparation;
previous versions, registration and continuity are preserved locally under
overnight_preparation_20261006. Scientific config/runtime, weights, input/reference
pins and all frozen experiment artifacts stay unchanged. No stage consumed or
real-image model executed during this launch preparation; zero Laura asset reads,
downloads/installations. No Git/remote/publish/deploy action.

Changed versionable files: scripts/run_uav_hybrid_finetune.py,
tests/test_uav_hybrid_finetune.py, docs/preprocessing/uav_hybrid_finetune_seed17.md,
README.md and this registry. Three ignored continuity records plus local launch
registration/validation/instructions are updated. Exact next action is Miguel's
manual `all` command; no further authorization words or intermediate human action.
Assistant scientific execution remains false; no automatic extra experiment or
adoption. Scientific limitations in the original full-training entry still apply.


### UAV-HYBRID-FINETUNE-R160-S17 — owner reduces DINO to one trial — 2026-10-07

Miguel explicitly requests one 30-epoch DINO training rather than five/150 epochs.
Retain the already-running first Kennedy fold; cancel the four future DINO
folds before model loading. Five completed MobileNet trainings and all shared
YOLO masks/checkpoints remain preserved. Effective budget: six classifier
trainings/180 epochs; original ten/300 launch/config records remain immutable
history. Scientific decision **PENDING**. This is a compute/evaluation-scope
reduction, not a new preprocessing, optimizer, architecture or epoch choice.

Paired comparison uses the same Kennedy validation source for YOLO, full MobileNet
and full DINO:2254 TRAIN/988 validation buildings, same predicted ROI/alpha,
seed 17, original pretrained initialization and fixed epoch 30. No single-source
DINO versus pooled five-source MobileNet ranking. Kennedy is retained because
it was already running first, not selected by DINO performance. All metrics,
minority/severe safeguards and claim limits remain. One source/seed does not
establish unseen-event generalization; Laura stays sealed. Initial trials should
default to one training per model unless wider confirmation is explicitly asked.

An additive controller uses the loaded loop's existing no-overwrite check:
explicit cancelled_by_owner.json-only directories block each future DINO fold
before mask/model work. The kept training completes/saves/verifies epoch 30;
then the original launcher intentionally emits DETENIDO at the cancelled next
fold. No interruption/restart/resume or current-weight/source/config modification.
Original partial-boundary status and logs are retained as historical evidence.
The completion reviewer waits for execution.lock release, verifies original
source/input pins, saved full models, cancelled folders and population/metric
pairing with constructors/forwards forbidden, writes a matched Kennedy report
and marks only the reduced scope completed/review-pending. Unexpected failure or
tampering remains pending review; no automatic new training or model adoption.

Eight new synthetic tests PASS, including the actual original fold-entry guard,
preserved running/config artifacts, idempotence, wrong/later-fold rejection,
watcher lock coordination, incomplete-result handling and matched report scope.
Original 23 runtime tests remain applicable to unchanged original sources.
No assistant scientific inference/training/pretrained-model loading, download,
installation, Git/remote/publish/deploy action. Cancellation/controller evidence
and prior handoff remain ignored in single_dino_scope_20261007; private advisor
context and the completed frozen experiment remain untouched.

Changed versionable files: scripts/uav_hybrid_dino_single.py,
tests/test_uav_hybrid_dino_single.py, this additive registry, README.md and the
full-training protocol scope header. Three ignored continuity records record
the effective scope and owner preference. Exact next action: let current Kennedy
DINO reach epoch 30, then inspect the automatically reconstructed matched report.
No extra authorization words, command, later DINO fold or final-event access.

### UAV-HYBRID-FINETUNE-R160-S17 — completed reduced scope reviewed — 2026-10-07

The owner-retained Kennedy DINO trial completed all 30 epochs and saved its full
final checkpoint before the original loop reached a cancelled source directory.
The terminal's `Partial/completed fold; do not overwrite or resume` message is
the expected boundary of the superseded five-DINO plan. Four DINO folds contain
only owner cancellation receipts; five completed MobileNet trainings remain.
Effective completed budget: six trainings/180 epochs. No remaining stage,
restart, retry, resume or additional command. Formal decision **PENDING**.

The automatic completion reviewer verified 740 source/weight pins, 61,636
input/reference pins, full training receipts and the source/group audit without
model construction or forward. An independent standard-library review then
verified all six saved model/artifact hashes, complete epoch 1–30 traces and
backbone updates and reconstructed paired metrics directly from saved
prediction records. All checks PASS; no scientific execution, new dependency,
download or Laura asset read. Original completed review artifacts stay unchanged.

Paired Kennedy comparison only:2254 TRAIN/988 VALIDATION, Hurricane Ian/UAS,
seed 17, fixed epoch 30, unchanged R160/alpha/ROI and prediction matching rules.

| Metric | YOLOv8 | YOLO → full MobileNet | YOLO → full DINOv3-S |
|---|---:|---:|---:|
| Macro F1 | 0.296081 | 0.418276 | 0.314707 |
| Weighted F1 | 0.341202 | 0.480293 | 0.378372 |
| Balanced accuracy | 0.466214 | 0.517665 | 0.369062 |
| Major + destroyed recall | 0.681818 | 0.631818 | 0.340909 |
| Severe FN, support 220 | 70 | 81 | 145 |
| Severe false alerts | 310 | 195 | 93 |
| Major recall, support 196 | 0.357143 | 0.474490 | 0.260204 |
| Destroyed recall, support 24 | 0.666667 | 0.541667 | 0.166667 |

Identical geometry:968 targets matched, 20 misses, 131 extra eligible proposals,
mean IoU 0.575533, foreground IoU 0.811073, Dice 0.884074. Both hybrids increase
macro F1 and reduce false alerts but omit more severe buildings; each fails
three of four prospective safeguards. Minority destroyed recall declines,
especially for DINO. No automatic KEEP or architecture ranking across events.
Five-source pooled MobileNet is preserved separately and is not compared to
single-source DINO. Kennedy was retained because already running, without
performance-based source selection. One source/seed, development reuse,
annotation-centered upstream crops, in-sample TRAIN detector proposals and
possible pretraining overlap limit generalization claims. Laura stays sealed.
No recipe, threshold or earlier checkpoint was selected from these results.

Observed paired-trial runtimes: MobileNet 10,021.67 s (~2 h 47 min), DINO 6,226.76 s
(~1 h 44 min). Original 23 runtime tests and 8 scope-control tests remain evidence for
unchanged code; this record-only block uses saved-artifact/hash and independent
metric checks rather than running new scientific or model tests.

Changed versionable records: README.md, this registry and
docs/preprocessing/uav_hybrid_finetune_seed17.md. The three ignored continuity
records now mark COMPLETED_REDUCED_SCOPE_REVIEWED while decision PENDING and all
new-execution flags remain false. Independent review evidence/prior-state
snapshots stay ignored under completion_review_20261007; matched result remains
single_dino_scope_20261007/resultado_es.md. Pinned sources/configuration, weights,
original receipts/logs and prior frozen-block artifacts remain unchanged.
No generated/private/model/input artifact added to versionable paths and no
Git/remote/publish/deploy operation. Next action: review these recorded results;
no further manual action is required to complete the requested reduced trial.


## UAV-HYBRID-NESTED-ORTHO-R160-S17 — prospective full-source comparison (2026-10-10)

**Owner decision:** Miguel requested the entire orthomosaic set and explicitly
selected a new comparison with overfitting control. Preparation approved; manual
Terminal launch only. Scientific decision **PENDING**, zero new scientific runs.
See [the complete protocol](docs/preprocessing/uav_hybrid_nested_orthomosaics_seed17.md).
This experiment supersedes the initial one-source preference for its explicitly
requested scope; it does not reopen the cancelled historical DINO folds.

**Problem/hypothesis:** full-classifier TRAIN loss decreased while Kennedy
held-out loss increased. Independent, grouped checkpoint selection may improve
classification without unacceptable severe-class regressions. This does not
establish that a historical earlier epoch would have had better macro F1.

**Controlled comparison:** all 3,242 development buildings across five original
OUTER source holdouts. Within each outer TRAIN, reserve a whole INNER source by
a frozen TRAIN-only minimum-class-support rule. Train fresh YOLOv8 and both full
classifiers on the remaining three sources; INNER never enters detector or
classifier updates. Select checkpoints by minimum INNER native loss (YOLO) or
detected-target cross entropy (classifiers), earliest exact tie, patience 5,
max 30 epochs. Freeze all three checkpoints before OUTER prediction. No CORE+INNER
refit. All systems use the same complete evaluation population and YOLO geometry.

**Fixed boundaries:** seed 17, plain R160, existing alpha validity/IGNORE 255 and
0% predicted-mask bounding-box ROI, batch 16, local CPU/fp32/four threads, original
classifier optimizer/LR recipe, fixed 0.50 localization/matching thresholds, no
augmentation, source download, installation, external GPU, extra seed, automatic
retry or final-event access. Budget 15 fits/maximum 450 epochs; runtime unknown.

**Evidence/required decision:** preparation audits all three roles and hashes;
quantitative model results and paired visual predictions remain pending manual
execution. Report pooled/equal-source and per-source/event/modality results,
per-class metrics/confusion/calibration, IoU/Dice/coverage/misses, severe FN and
false alerts. Apply existing minority/severe safeguards against the fresh matched
YOLO, and use the same representative buildings for all three visual comparisons.
No automatic KEEP or winner. Final decision remains **PENDING** until review.

**Limitations:** detected-only classifier selection excludes INNER misses;
TRAIN proposals are in-sample, and upstream crops are annotation-centered.
Existing source/duplicate grouping cannot prove absence of unknown cross-source
flight or perceptual-duplicate relationships. Three training sources differ from
the historical four-source/fixed 30 recipe: old metrics are context rather than a
causal ablation of early stopping. One seed and source holdout do not establish
unseen-event generalization. Laura remains sealed.

**Execution/continuity:** new config, runtime, manual wrapper, protocol and tests
use a separate ignored output root. Old configs, code, models, reports, consumed
authorizations and cancelled folds stay unchanged. Preparation and saved-result
verification do not run scientific models. Partial work stops for review. No Git,
remote, publication or deployment operation is included.

Preparation verification (2026-10-10):15 new implementation tests and 5 existing
alpha-validity tests PASS; native integration uses only artificial images/random
weights.22 final checks PASS, 740 new source/weight pins and 12,975 input pins
verified; original 740 source and 61,636 input/reference pins unchanged. Exact
five-source OUTER coverage and disjoint CORE/INNER/OUTER groups/hashes PASS. Zero
scientific execution and zero Laura reads. Manual launch is prepared; runtime
unknown, no new performance result or architecture adoption. All generated
preparation/continuity artifacts remain ignored and local-only.


## UAV-HYBRID-FIXED-KENNEDY-R160-S17 — historical fixed 4+1 preparation (2026-10-11)

**Owner decision:** Miguel explicitly requested "entrenar con cuatro y evaluar
con el quinto", returning to the historical fixed 30 method with Kennedy Green
held out. This supersedes the prepared, unexecuted nested 3+1+1 workflow; its
launch is closed and its pinned files/evidence preserved. Prior cancelled DINO
folds and completed runs remain closed. Scientific decision **PENDING**.
See [the manual protocol](docs/preprocessing/uav_hybrid_fixed_kennedy_seed17.md).

**Method:** four complete development TRAIN sources (San Carlos, Ft. Myers,
Ida, Idalia;2,254 buildings), Kennedy-only evaluation (988). There is no INNER
selection source or early stopping. Full MobileNet and DINO each restart from
their original local pretrained weights, seed 17,30 fixed epochs; always epoch 30.
Held-out loss logging cannot change gradients, epoch selection, threshold or
budget. The exact matched historical four-source YOLO and complete masks are
verified/reused: zero new YOLO fits/inference. Two new classifier fits/60 epochs
are prepared for owner manual launch; the assistant performs no scientific run.
Actual classifier TRAIN excludes buildings without eligible original predicted
associations; all 2,254 are retained in this verified cache, with the existing
source/event/class attrition audit retained.

**Fixed evidence requirements:** identical historical R160/alpha/ROI, optimizer,
CPU/fp32/four threads, batch 16, fixed 0.50 proposal/mask-match rules, no augmentation.
All 988 evaluation buildings count, including misses and extra proposals. Report
classification/per-class/confusion/calibration and segmentation/coverage/miss
metrics by source/event/modality, paired representative visuals and the existing
four severe/minority safeguards. No automatic architecture adoption or KEEP.

**Consequences/limitations:** this exact recipe already has Kennedy results;
repetition alone is not evidence of improvement or new overfitting control.
One fixed source is not a pooled five-source evaluation. Kennedy has already
informed development, and cannot serve as an untouched final test. One seed,
in-sample TRAIN proposals, annotation-centered upstream crops, unknown flight/
near-duplicate relationships and pretraining overlap limit claims. Laura stays
sealed. No new preprocessing step or rejected-step reintroduction.

**Completion boundaries:** new strict scope-overlay config/runtime/manual
wrapper/protocol/tests use an independent ignored output root. Historical
configs, code, models, masks, receipts, reports and authorizations remain intact.
Source/group/hash audit and model-free preparation/review are required. One
manual launch only, stop on error; no retry/resume, extra seed/fold, dependency,
download, external GPU/service, Git/remote, publishing or deployment operation.


Preparation verification (2026-10-11):11 new scope/launch tests +23 historical
full-training tests and 5 alpha-validity tests PASS (39).13 final checks PASS;
742 source/weight and 22,721 input/reference pins verified. Current manual
preflight passes; old nested/historical full-training gates remain closed.
All 2,254 TRAIN buildings retain eligible associations; all 988 Kennedy targets
remain in evaluation. Historical 740 source and 61,636 input/reference pins and
unexecuted nested preparation pins stay unchanged. Zero scientific training/
inference and zero Laura reads. Source/group/hash audit PASS, unknown flight/
perceptual relationships remain a limitation. Small text-only new versionable
files, no credential matches; all generated/private artifacts stay ignored.
No Git/remote/publishing/deploy operation. Manual execution is prepared and has
not started; no performance result or architecture adoption is claimed.


## UAV-HYBRID-FIXED-KENNEDY-R160-S17 — completed repeat and review (2026-10-11)

Miguel manually completed both requested full-classifier fits, 30 epochs each,
seed 17/final epoch 30, four complete TRAIN orthomosaics 2,254 buildings / fixed
Kennedy Green 988 evaluation buildings (Hurricane Ian/UAS). Historical matching
four-source YOLO and masks were reused without new YOLO training/inference.
Operational COMPLETED_REVIEWED; scientific **PENDING**. No further run is needed
or authorized. See [the result record](docs/preprocessing/uav_hybrid_fixed_kennedy_seed17_results.md).

| Metric | YOLOv8 | YOLO → full MobileNet | YOLO → full DINOv3-S |
|---|---:|---:|---:|
| Macro F1 | 0.296081 | 0.418276 | 0.314707 |
| Weighted F1 | 0.341202 | 0.480293 | 0.378372 |
| Balanced accuracy | 0.466214 | 0.517665 | 0.369062 |
| Major + destroyed recall | 0.681818 | 0.631818 | 0.340909 |
| Severe FN, support 220 | 70 | 81 | 145 |
| Severe false alerts including extras | 310 | 195 | 93 |
| Major recall, support 196 | 0.357143 | 0.474490 | 0.260204 |
| Destroyed recall, support 24 | 0.666667 | 0.541667 | 0.166667 |

Identical geometry:968 targets matched, 20 misses, 131 extra eligible proposals;
mean IoU 0.575533, foreground IoU 0.811073, Dice 0.884074, coverage 0.979757.
MobileNet improves global classification and reduces false alerts but omits 11
additional severe targets; DINO omits 75 additional severe targets. Both fail
three of four existing minority/severe safeguards. Retain YOLO as this paired
reference; no automatic KEEP or architecture adoption.

Both classifiers exactly reproduce previous Kennedy predictions, metrics,
sample lists, backbone-update evidence and all 30 epoch model-state hashes,
losses/LR/orders. This verifies reproducibility of an identical seed/recipe,
not a performance improvement or independent-seed robustness. TRAIN loss
falls MobileNet 0.791734 → 0.005444 / DINO 0.808358 → 0.000374, while detected-only
held-out loss rises 1.241043 → 2.177636 /1.238954 → 3.644549, consistent with
overfitting. Logged loss minima at epoch 2 are diagnostic only; no earlier
checkpoint is selected and improved earlier macro F1 is not established.

Actual batch 10522.26 s (~2 h 55 min); model runtimes 7206.95 s /3263.69 s. Each fit
completes 4230 optimizer steps and 67620 presentations. Native offline completion
review verifies 742 source/weight and 22721 input/reference pins, mask pairing,
full epoch 30 checkpoints and all saved artifact hashes. Independent standard-
library review reconstructs all three metric tables and exact previous traces:
11 checks PASS. Existing 39 implementation/alpha tests remain evidence for
unchanged training code; this record-only review runs no new scientific model.

One fixed source/seed and development reuse do not support pooled-five-source
or unseen-event claims. In-sample TRAIN proposals, annotation-centered upstream
crops, possible pretraining overlap and unknown flight/perceptual relationships
remain limitations. Existing source/building/group/hash isolation holds. Laura
stays sealed, zero final-event assets/classes/metrics read. No preprocessing,
threshold, architecture, hyperparameter or earlier-checkpoint decision changed.

Changed versionable records: README.md, this registry, and new fixed 4+1 result
record. Pinned preparation/runtime/config/tests/documentation and original
models/masks/reports/completion receipts remain unchanged. Private continuity
now marks COMPLETED_REVIEWED with all new-execution flags false; original state
and runtime report/status are snapshotted under the ignored completion review.
No generated/image/model/private/credential artifact added to versionable paths,
and no Git/remote/publish/deploy operation. Next action: discuss these tradeoffs
and curves at the advisor meeting; no extra fold/seed/model/retry authorized.


## UAV-HYBRID-FIVE-ORTHO-R160-S17 — correction to whole-set evaluation (2026-10-11)

**Owner clarification:** Miguel reiterated that macro F1 must cover the complete
orthomosaic set, following his earlier all-source request and four-TRAIN/one-
evaluation recipe instruction. The fixed Kennedy repeat evaluated only 988
buildings and did not fulfill that intended coverage. Correct coverage is five
source rounds, each using four complete TRAIN sources and holding out the
remaining complete source. All models share that round's split, and the held-
out source rotates across rounds. Each of 3,242 buildings is evaluated once.
See [the corrected protocol](docs/preprocessing/uav_hybrid_five_orthomosaics_seed17.md).

**Preserved scientific recipe:** seed 17,30 fixed epochs, always epoch 30,
validation-loss logging only, no INNER split/early stopping, original local
CPU/fp32/four threads, R160/alpha/ROI/optimizer and fixed 0.50 matching unchanged.
No preprocessing, threshold, hyperparameter or architecture decision is changed
on the basis of Kennedy results. This changes evaluation coverage, not the
historical training algorithm or overfitting control.

**Reuse/remaining budget:** all five YOLO controls and full MobileNet fits exist
and their saved predictions cover the whole set. Latest Kennedy MobileNet/DINO
exactly reproduce their earlier matching full-training traces and predictions;
reuse the latest Kennedy receipts and original other-source MobileNet fits.
YOLO full-set macro F1 is 0.423580; MobileNet 0.516572. DINO full-set macro F1
is PENDING, 1/5 folds completed; its Kennedy 0.314707 is not a whole-set score.
Only four fresh DINO fits are prepared (San Carlos, Ft. Myers, Ida, Idalia),
30 epochs each, 120 total, from original local pretrained weights. Complete
original per-fold masks are reused: zero new YOLO fit/inference, zero new
MobileNet fit, and no repeated Kennedy fit.

**Outputs and evaluation:** fresh DINO artifacts use a new ignored root with
per-run classifier config provenance and per-source mask-cache provenance.
Historical cancellation directories/markers, original consumed authorization
and completed single-source/nested records remain unchanged. Report pooled
macro F1 on all 3,242 predictions and equal-source mean separately; do not pool
an incomplete DINO model. Include per-source/event/modality and full class/
confusion/calibration/segmentation/coverage/severe metrics, common representative
visuals and existing minority/severe safeguards. Formal **PENDING**, no automatic
KEEP or architecture winner. Audit source/building/group/hash isolation in each
round and unique complete evaluation coverage.

**Limits and execution:** known development sources, one seed, no independent
stopping control or unseen-event claim. In-sample TRAIN proposals, annotation-
centered upstream crops, possible pretraining overlap and unknown cross-source
flight/perceptual links remain limitations. Laura sealed. Preparation/model-free
saved-result verification only; owner manual launch, stop on any partial/error,
no automatic retry/resume, extra source/seed/model/backend, download/install,
external GPU/service, Git/remote, publish or deploy. Next action after preparation:
Miguel may manually launch the four missing DINO source fits; no assistant
scientific execution is authorized.


Whole-set preparation verification (2026-10-11):12 distinct new tests and 5
alpha tests PASS; synthetic 30-epoch integration uses artificial images/random
weights only.12 final checks PASS, 748 source/weight and 61,746 input/reference
pins verified. Five disjoint source rounds cover exactly 3,242 unique evaluation
buildings. Whole YOLO/MobileNet metric tables reconstruct the historical pooled
results exactly; DINO global metrics remain absent at 1/5 completed folds.
Six reused classifier receipts verify with original config/cache provenance.
All historical execution namespaces and four cancellation markers unchanged.
Manual preflight PASS for only the four missing DINO fits; no new scientific
launch/model/checkpoint, forward or final-event read. Shell syntax and diff
checks PASS, no new credential/data/image/weight/private file in versionable
paths. All generated preparation and private continuity stay ignored. Formal
PENDING; owner manual execution prepared, assistant execution remains false.


## UAV-HYBRID-FIVE-ORTHO-R160-S17 — completed whole-set comparison and review (2026-10-12)

Owner reports completion of the manual five-source block. All four missing DINO
fits completed, 30 fixed epochs each/120 total, ~3 h 39 min; reuse all five YOLO and
MobileNet results plus completed Kennedy DINO. All three systems evaluate the
same 3,242 unique buildings exactly once, with four complete TRAIN sources and
one held-out source in each of five rounds. Epoch 30/seed 17 and fixed 0.50
thresholds, preprocessing, masks and training recipe unchanged. See
[the reviewed whole-set results](docs/preprocessing/uav_hybrid_five_orthomosaics_seed17_results.md).

| System | Pooled macro F1 | Equal-source macro F1 | Weighted F1 | Balanced accuracy | Severe recall | Severe FN | Severe false alerts |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLOv8n | 0.42358 | 0.38561 | 0.47073 | 0.48518 | 0.64069 | 272 | 597 |
| YOLO→MobileNet | 0.51657 | 0.44330 | 0.55199 | 0.54539 | 0.59577 | 306 | 344 |
| YOLO→DINOv3 | 0.44302 | 0.38085 | 0.48161 | 0.44353 | 0.42272 | 437 | 236 |

Pooled macro F1 is computed over all building predictions and detection extras;
it is distinct from the mean of five source F1 values. MobileNet improves F1 in
all four pooled classes but decreases destroyed recall and combined severe
recall, adding 34 severe misses. Idalia macro F1 and severe recall deteriorate.
DINO trails MobileNet in pooled classification and severe recall, with fewer
severe false alerts. Shared masks give identical class-agnostic segmentation:
3,173 matched/69 missed targets, 403 extra detections, coverage 0.97872,
mean IoU 0.64033, foreground IoU 0.79400, Dice 0.87292. Full source/event/modality,
class precision/recall/F1, confusion, calibration and class-IoU results remain
in the saved comparison JSON; conditional classifier results exclude 69 misses.
Both hybrids fail three of four registered safeguards. Formal **PENDING**;
no architecture winner/KEEP or further experiment follows automatically.

All ten classifier traces show declining TRAIN loss and final evaluation loss
above first-epoch loss; minimum evaluation loss is at epochs 1–3. This supports
an overfitting/overconfidence concern, not retrospective checkpoint selection
or a claim about earlier macro F1. Known development sources, one seed, no
independent stopping split, annotation-centered crops, in-sample training
proposals and unresolved cross-source flight/perceptual/pretraining overlap
remain limitations. Ian source holdouts do not constitute unseen-event testing.
Laura stays sealed.

Offline completed-batch verification PASS:748 source/weight pins and 61,746
input/reference pins, five isolated source rounds and ten classifier receipts.
Independent standard-library prediction-level review:1,940 checks PASS,
reproducing pooled and every source/event/modality classification, confusion,
severe and geometry metric, receipt/artifact hashes and 30-epoch full-training
evidence. Zero review model forwards/trainings/final-event asset reads.
Original batch/report/comparison artifacts, historical namespaces and four
cancellation markers preserved. No implementation changed; no additional
implementation test needed beyond saved 12 scope/integration +5 alpha PASS.
README/new results record and ignored execution plan/workflow/state/review note
updated to operational COMPLETED_REVIEWED, scientific PENDING; stale 1/5 DINO
progress corrected to 5/5. Generated outputs remain ignored. No Git/remote,
external service, publish/deploy or added data/weights/credentials. Next action:
discuss the complete classification/severe-recall tradeoff with the advisor;
any further experiment needs Miguel's separate authorization.


## UAV-HYBRID-SEVERE-UNION-R160-S17 — authorized cached test, completed and reviewed (2026-10-12)

Miguel explicitly accepted the proposed fixed prediction rule with "vale vamos
a probar eso". Assistant execution is authorized only for this saved-result
comparison, not new training/inference or another rule. Before scoring, freeze:
keep MobileNet unless class 0/1 while original YOLO same proposal class 2/3; then
keep YOLO class. Both-severe disagreements keep MobileNet. Prediction class/
identity/confidence alone enter the fusion; target labels and mask-IoU are
restricted to pairing audits and evaluation. No threshold/source/rule search.
See [frozen protocol](docs/preprocessing/uav_hybrid_severe_union_seed17.md) and
[complete results](docs/preprocessing/uav_hybrid_severe_union_seed17_results.md).

All 3,242 development buildings/five complete 4+1 source rounds, seed 17/fixed
30 epochs, same 8,467 proposals/masks and confidence/mask-match 0.50. Native cache
and five MobileNet receipts verified; original whole-set YOLO/MobileNet metrics
reproduced exactly. This changes four-class predictions, not the recall endpoint
or a separate binary crop-alert definition. Include misses/extra detections.

| System | Pooled macro F1 | Weighted F1 | Balanced accuracy | Equal-source macro F1 | Severe recall | Severe FN | Severe false alerts |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLO | 0.42358 | 0.47073 | 0.48518 | 0.38561 | 0.64069 | 272 | 597 |
| MobileNet hybrid | 0.51657 | 0.55199 | 0.54539 | 0.44330 | 0.59577 | 306 | 344 |
| Fixed severe union | 0.47877 | 0.52337 | 0.55824 | 0.43203 | 0.73976 | 197 | 718 |

Versus YOLO:75 additional severe recoveries, zero severe losses, macro F1
+0.05519 and recall+0.09908, at 121 additional false alerts (91 newly flagged
matched nonsevere buildings +30 unmatched severe detections),1.61 extra false
alerts per recovered severe building. Versus MobileNet:109 recovered, 374 extra
false alerts, macro F1-0.03781. Macro F1 and severe recall improve over YOLO in
all five sources; all four pooled class F1 values improve. All four inherited
safeguards pass; nine supported severe source-class cells are stable/improved.
Idalia destroyed support 1 does not establish class robustness. Full class,
confusion, source/event/modality, calibration and segmentation metrics saved.

Masks/coverage/geometry identical:3,173 matched, 69 missed, 403 extra detections,
mean IoU 0.64033/foreground 0.79400/Dice 0.87292. No fused class probability exists;
upstream softmax values remain clearly separate, diagnostic localization
calibration only. Five paired visual sheets/60 panels use the same 20 previously
registered representatives and were all reviewed; expected recoveries and new
false alerts visible, geometry unchanged. Not a prevalence estimate.

Ten behavioral +five alpha tests PASS; initial module-name test discovery failed
without running tests and was corrected to unittest discovery. Native baseline
verification covers 748 source/weight pins and 61,746 input/reference pins,
source/building/group/hash isolation and 3242 unique evaluation IDs. Independent
standard-library review 33,704 checks PASS, including all 8,467 class decisions,
probability semantics, every pooled/source/event/modality metric, all hashes,
recoveries and historical state preservation. Completed verifier PASS. Cached
execution 50.31 s; zero models/forwards/trainings/final-event asset reads.

Formal **PENDING**, operational COMPLETED_REVIEWED. The hypothesis was formed
after development-result inspection, one seed/known sources only, no false-alert
budget or independent confirmation. Existing overfitting, annotation-centered
upstream crops, in-sample training proposals and unresolved cross-source
flight/perceptual/pretraining limitations persist. Laura sealed. Original
scientific outputs/configs and old launch/cancellation gates unchanged.
No automatic adoption or further rule/seed/model/backend/threshold evaluation.
Next action: Miguel/advisor review 75 recoveries versus 121 extra false alerts;
any confirmation requires separate bounded authorization.

Added versionable config/script/test/protocol/results doc; README/registry and
ignored local execution plan/workflow/state/advisor progress/review records
updated. Generated predictions/images/QA stay ignored. No new data, weights,
credentials, dependency, external service, Git/remote operation or deployment.

## UAV-HYBRID-SELECTIVE-MARGIN020-R160-S17 — completed, joint objective failed (2026-10-13)

**REJECT for this fixed rule at seed 17; joint objective failure.** Default
MobileNet; override only minor damage with the same-proposal YOLO major/
destroyed class if p_mobile[1]-p_mobile[yolo_class]<=0.20. All 3242 buildings,
five complete 4+1 rounds, unchanged seed 17/epoch 30 masks and thresholds.
No other margin/rule/seed, model forward or training evaluated.

| System | Pooled macro F1 | Severe recall | Severe FN | False severe alerts |
|---|---:|---:|---:|---:|
| YOLOv8n | 0.42357982 | 0.64068692 | 272 | 597 |
| MobileNet | 0.51657236 | 0.59577279 | 306 | 344 |
| Selective margin 0.20 | 0.51562735 | 0.60105680 | 302 | 352 |

Neither strict joint target passes. Versus MobileNet: four severe recoveries,
no severe loss, eight extra false alerts and macro F1−0.00094501. Versus YOLO:
30 additional severe misses. Only 20 saved proposals change, 12 eligible.
Three of four inherited safeguards fail; supported destroyed recall drops in
Kennedy/Ft.Myers and major recall drops in Idalia. No automatic adoption or
broader rejection of all ensembles. Major exact-class recall is unchanged
versus MobileNet; destroyed exact-class recall gains one target.

Twelve behavioral/five alpha tests PASS; native 748/61746 pins and both
baselines reproduced exactly; independent 33721 checks PASS; five paired
sheets/same 20 representatives reviewed (no eligible override in those cases).
Coverage/mask geometry unchanged, all prior artifacts/state namespaces and
cancellation markers preserved. Execution 83.73 s; zero model/train/Laura reads.
Known development/one-seed/posthoc hypothesis and classifier overconfidence
remain limitations. Frozen evaluation artifacts retain pre-review PENDING;
this registry and reviewed result document carry REJECT. No subsequent margin,
rule, seed or model is authorized; original scientific decisions unchanged.
[Protocol](docs/preprocessing/uav_hybrid_selective_margin_seed17.md) and
[complete reviewed results](docs/preprocessing/uav_hybrid_selective_margin_seed17_results.md).
Generated predictions/visuals/QA and continuity records remain ignored; no
new data/weights/private/credentials/dependencies/external/Git/deploy.


## UAV-RTMDET-FIVE-ORTHO-R160-S17 — whole-set preparation (2026-10-17)

**PENDING; preparation only. Native execution BLOCKED pending feasibility.**
Miguel approved proceeding with RTMDet and corrected the comparator to global
YOLOv8n macro F1, rather than Kennedy alone. Prepared protocol:
[RTMDet whole-set comparison](docs/preprocessing/uav_rtmdet_five_orthomosaics_seed17.md).
New config: `configs/uav_rtmdet_five_orthomosaics_seed17.json`.

Reference pooled macro F1 **0.4235798212** covers all 3,242 held-out buildings
and extra detections from five four-source-TRAIN/one-source-evaluation rounds.
The 0.296081 Kennedy result and 0.38561 equal-source mean are distinct diagnostic
aggregations and cannot replace this comparator. Planned candidate scope is
five 30-epoch seed 17 full-model trainings/150 epochs; none executed or authorized
to launch here. Reuse all historical YOLO controls without new inference.

Hypothesis: a different native feature extractor and dynamic instance head may
improve damaged-roof recognition while retaining coverage. Public COCO accuracy
is motivation only; no UAV improvement, local training time or MPS support is
claimed. Preserve fixed R160/zero-context/alpha policy/exact Pillow 9 targets,
no augmentation, fixed final epoch 30/confidence 0.50/mask match 0.50. Native
optimizer/loss/normalization and alpha-valid gradients/assignment still need
prospective implementation and validation before launch. No rejected step reopened.

Primary requested goal: global macro F1 strictly above 0.4235798212. Existing
safeguards remain: severe recall must exceed 0.6406869221, severe misses must
not increase above 272, equal-source F1 floor-0.01, supported major/destroyed
cell recall floor-0.05 (n>=20). Report false alerts, complete classification,
segmentation, calibration/source/event/UAS metrics and same representative
samples. MobileNet's global 0.51657 remains an additional classification reference,
not a relabeled YOLO baseline. No automatic KEEP from a single seed.

Separate isolated arm64 Python 3.11/PyTorch 2.1.2/torchvision 0.16.2/NumPy 1.26.4/
MMCV 2.1.0/MMEngine 0.10.7/MMDetection 3.3.0 stack proposed, not installed or
verified as a complete transitive lock. Existing .venv is preserved. CPU
operators require actual compilation/synthetic checks; latest MMCV 2.2 cannot
silently replace the<2.2 constraint. No runtime/checkpoint download or install
is authorized by preparation. Proposed<=1.5x matched training-time budget is a
feasibility criterion, not a measured duration or mid-training stopping rule.

Eight metadata/safety tests and five existing alpha tests PASS. The standard
unittest discovery invocation is required because tests/ is not an importable
package. Offline metadata preparation verifies five source/group/hash boundaries,
all 3,242 unique held-out cases, unchanged input flags and global reference F1
arithmetic; it reads no imagery, constructs no models and starts no epochs.
Unknown flight/sequence/perceptual links remain limitations; no new duplicate
search, mask-pixel or model visual audit is claimed. Known development sources,
annotation-centered crops, one seed and unknown pretraining overlap prevent
unseen-event claims. Laura remains sealed.

Versionable files changed: new config, offline preparation script, eight-test
module and protocol; additive README and this registry entry. Ignored execution
plan/workflow/state and preparation receipts record the operational scope. Old
scientific configurations, native registration and selective-margin REJECT are
preserved. No data/weights/generated binaries/credentials added to versionable
paths; no installation, new model execution, Git mutation, publish or deploy.

Next separate consent: isolated runtime/dependency acquisition and installation,
CPU-operator build and artificial-input operator checks only. Pretrained weight
acquisition, real-model/alpha integration checks, timing and manual scientific
launch remain subsequent separately bounded gates. No training command is
advertised before those requirements pass.


### UAV-RTMDET-FIVE-ORTHO-R160-S17 — isolated CPU components verified (2026-10-17)

Miguel explicitly answered "si" to isolated runtime/dependency acquisition and
installation plus artificial component checks, without weights or scientific
training. Completed operation `UAV-RTMDET-ENV-CPU-20261017`; scientific PENDING.
Portable arm64 Python 3.11.10 and a separate virtual environment contain torch 2.1.2,
torchvision 0.16.2, numpy 1.26.4, mmcv 2.1.0, mmengine 0.10.7 and mmdet 3.3.0.
All 49 installed distribution versions are recorded in the new feasibility lock;
full dependency download hashes/provenance and local wheel remain ignored.

MMCV's published source checksum and Python's published archive checksum pass.
The build needed explicit existing SDK/libc++ paths and a new-Clang diagnostic
compatibility flag for the old PyTorch headers, plus CPU-only build probing.
No system toolchain or upstream code was changed;531 non-generated source files
match the official source. Initial build failures/logs remain preserved. Current
CPU components pass; MPS support and full native-model feasibility are not claimed.

Eight actual artificial checks PASS: NumPy bridge, compiled CPU NMS/batched NMS,
torchvision NMS, native Conv/BN forward/backward, native Dice finite gradients,
COCO mask roundtrip, and upstream tiny-config resolution without model/download.
Six new permission/scope tests PASS. `pip check` PASS. Old .venv versions,
requirements lock and historical native registration hashes remain unchanged.
No UAV/final-event imagery reads, pretrained weights, full-detector construction,
real-data timing, training, accuracy measurement or scientific decision.

The native recipe confirms SyncBN and its 0–255 mean/std adapter; four-class
pretrained transfer, CPU normalization/SyncBN conversion, alpha-safe assignment/
Dice, common output conversion and actual timing remain pending. Software-version
and native-loss differences limit future architecture-only claims. Global YOLO
reference stays 0.4235798212/five source rounds/3242 cases, severe recall 0.6406869221;
all minority/source safeguards and Laura seal unchanged. No preprocessing adopted.

New versionable files: isolated direct constraints, complete version inventory,
artificial component checker and its scope tests. README and protocol receive
current completion notes; this entry records the technical outcome. The original
pre-install preparation receipts/config remain immutable historical snapshots.
Ignored installation/runtime/build/receipts and execution plan/workflow/state are
updated. No large binary, source data or credentials added to versionable paths;
no Git mutation, publication, deployment or unrelated file deletion.

Installation/component authorization is consumed and closed. Prepare the native
adapter next; official pretrained-weight acquisition/checks, real-data timing,
manual five-fold scientific launch, retry or later seed need separately bounded
owner authorization. Eight artificial checks do not authorize a scientific run.

### UAV-RTMDET-FIVE-ORTHO-R160-S17 — manual execution prepared (2026-10-18)

Miguel requested all remaining preparation and a terminal command for his own
execution. He separately authorized downloading the official 22,757,492-byte
checkpoint and testing it on artificial images. SHA256
`ec670f7ee9e20bd7931e15f15b7016f7fe531baaab81f2e6153382d046111885`
matches the published filename prefix; MD5 matches the official server ETag,
and TLS verification was enabled. Checkpoint stays ignored; no redistribution.
Code license Apache-2.0 is not a claim about separate checkpoint/data rights.

Native RTMDet-Ins-Tiny now transfers 540 backbone/neck/box/mask tensors; only six
class-prediction tensors change from COCO80 to damage 4. CPU BN retains pretrained
affine/running state; inherited downloads disabled. Native BGR mean/std adapter
keeps R160 geometry and black invalid RGB. Invalid anchor centers excluded;
alpha-masked native Dice ignores invalid numerator/denominator pixels. All-valid
full losses equal the unmodified native head exactly, invalid mask-target edits
do not change losses, invalid-pixel Dice gradients are zero, native backward and
RGB-only prediction pass. Actual official-weight artificial optimizer/prediction
check PASS with two artificial images; no UAV model forwards.

Prospective recipe: seed 17, batch 16, CPU/four threads/fp32, five existing 4+1
source rounds, 30 complete epochs each, fixed epoch 30, no augmentation or early
stopping. AdamW lr 0.00025, decay 0.05 except norm/bias, three-epoch linear warmup
then cosine to 0.05 of base; native losses, no EMA. Full-system comparison because
framework/version/loss/optimizer also differ. Save final model+optimizer only,
with all 30 epoch losses/counts/model hashes and curves; earlier checkpoints are
not retained to control storage. No validation-driven epoch/threshold selection.

Full asset/target/group/hash audit PASS:3,242 buildings, five distinct holdouts,
each building evaluated once; known source/building/group separation passes.
Exact historical Pillow 9 masks reused, no Laura assets. Cached YOLO predictions
reproduce pooled macro F1 0.42357982120034654, severe recall 0.6406869220607662,
272 severe FN and 597 severe false alerts. This global endpoint is primary;
equal-source and Kennedy-only F1 are separate. Minority/source guardrails remain.
28 experiment/adapter/scope tests and five existing alpha regression tests PASS.

The offline manual launcher first measures a separate technical train epoch and
validation-loss pass. Only a projected five-round train/validation cost <=1.5x
historical 16,051.5054 seconds enables the manual scientific block. Timing is an
estimate excluding final inference, not a hard elapsed-time guarantee. Each
scientific fold restarts from the official weight, never the technical model.
Saved masks reconstruct all metrics; hashes and epoch coverage detect changes.
Partial runs preserve artifacts and close gates; no automatic resume/retry.

Scientific decision `PENDING`: no real-data timing, scientific training or new
UAV inference performed in this preparation. One seed cannot establish stable
superiority. Annotation-centered crops, same-event source overlap, unknown
pretraining overlap and incomplete flight/perceptual duplicate grouping limit
claims; Idalia has one destroyed example. Laura remains sealed. Future seeds,
models, retries and assistant scientific execution remain unauthorized.

New execution config, native adapter, data/evaluation helpers, Python/shell
launcher, artificial tests and detailed execution protocol are prepared. README
and this registry updated; earlier preparation/config/receipts preserved. Local
plan/workflow/state and all binaries/weights/reports stay ignored. No Git-state
change, remote operation, publication/deployment or unrelated deletion.
Exact next action: Miguel runs the command in the new protocol; one manual
technical timing followed conditionally by five 30-epoch scientific trainings.

### UAV-RTMDET-FIVE-ORTHO-R160-S17 — CPU timing gate failed (2026-10-18)

Technical decision `BLOCKED` under the registered Mac CPU time budget;
scientific quality decision `PENDING`. Miguel ran the prepared manual command.
It completed one technical first-fold training epoch (2254 samples/141 optimizer
steps/181.7505254 s), a validation-loss-only pass (988 samples/zero optimizer
steps/25.5816401 s) and a technical checkpoint save (0.4894857 s).

Projected fivefold 30-epoch training/validation cost 33978.9549435 s (9.43860 h)
exceeds the frozen 24077.2580644 s (6.68813 h) ceiling. Ratio to historical YOLO
16051.5053763 s is 2.11687; the projection is 41.12% above the ceiling. Final
scientific inference is excluded. This is a one-epoch estimate, not an elapsed
runtime guarantee. PyTorch deprecation warnings did not cause the stop.

No scientific training, scientific evaluation or quality-based selection started;
no RTMDet macro F1, minority-class/segmentation/calibration result or comparative
scientific visuals exist. Global YOLO reference 0.42357982120034654/3242 buildings
is unchanged. Technical loss values must not be interpreted as comparative F1.
Technical checkpoint cannot initialize a scientific fold. Laura remains sealed.

Read-only review independently recomputed the projection from all five frozen
fold sizes, checked the budget and train/validation counts, verified all 34
source hashes against the timing receipt and confirmed absence of scientific
output/completion. No model forwards or new UAV asset reads during the review;
no source-code change, so no new behavioral tests needed. The prior 33 preparation
tests remain historical evidence, not a timing or scientific accuracy result.

Timing is consumed; unused science authorization is closed. No automatic retry,
resume, budget override, epoch/input reduction, backend change, next model or
seed. A new bounded owner decision is required to alter the cost requirement or
prepare another execution. Full quality remains untested on this model.

New timing-review document and README/registry status updated. Ignored local
plan/workflow/state and review evidence synchronized; original execution config,
source/weight/preparation/timing receipts and technical checkpoint preserved.
No data, weights, generated/private artifacts or credentials in versionable
paths; no Git mutation, remote, download/install, publication or deployment.

### UAV-RTMDET-FIVE-ORTHO-R160-S17 — same experiment in two manual sessions (2026-10-20)

Miguel requests the same RTMDet experiment in two terminal commands, with no
change relative to uninterrupted execution. New manual scope splits the five
independent rounds 3+2, pausing only after full fold 3 training/evaluation and
verification. Each fold starts a new model/AdamW optimizer with seed 17 and the
official checkpoint; no cross-fold optimizer continuation was ever needed.
The exact original scientific recipe/config hash remains unchanged.30 epochs,
R160, batch 16, CPU 4 threads/fp32, native losses/optimizer/schedule, alpha rule,
noaug, thresholds, epoch 30, populations/groups and all evaluation penalties
remain identical. Global YOLO reference 0.42357982120034654/3242 unchanged.

The owner requests the previously estimated total work in two sessions rather
than one. This new bounded scope supersedes total-cost refusal for this owner
execution; it does not claim a speedup. Total 9.4386 h estimate remains, split
5.4900 h and 3.9486 h plus final evaluation/checks; actual time can vary. Previous
failed 1.5x gate/config/source/timing/weight/preparation receipts and technical
checkpoint remain preserved/closed. No repeated technical epoch and no use of
its learned parameters for any scientific fold. No automatic next session.

12 new tests PASS. Actual pinned native RTMDet with official weights and
artificial images was run as five consecutive 30-epoch rounds and 3+2 rounds in
three fresh processes (300 artificial epochs across the two comparison paths).
All 150 corresponding per-epoch model hashes/losses, five final optimizer-state
hashes, RGB-only predictions, packed masks and grouped metrics match exactly.
This is artificial scheduling verification, not duplicate UAV science or a new
quality result. Full target/source/group/input/weight/environment preflight PASS;
all 49 versions and frozen source hashes verified. Real scientific training and
inference during preparation: zero. Final-event accesses: zero.

New launcher preserves/verifies full per-fold model/history/curve/mask/output
hashes and session completion receipts. Part 2 rejects changed preparation or
part 1 artifacts before training. Completed commands verify without retraining.
Partial sessions cannot retry/resume automatically. Session 1 completes rounds 1–3;
only session 2 completes rounds 4–5 and the pooled 3242-building report. No tuning,
source/epoch/threshold selection from partial results. Source/minority/severe,
calibration, segmentation and representative-sample requirements are inherited.
One seed, annotation-centered known-development crops, unknown pretraining
and incomplete flight/perceptual groups remain limitations; Idalia destroyed
support 1. Laura stays sealed. Scientific decision `PENDING`.

New versionable split config, Python/shell launcher, native equivalence/scope
tests and protocol; README/this registry updated. Earlier frozen execution
files are unchanged. Ignored local plan/workflow/state and preparation/tests/
equivalence receipts updated. No new versionable data, model weights,
private/generated artifacts or credentials, dependency/download/external
request, Git mutation or publishing/deployment.

Next: Miguel runs `bash scripts/run_uav_rtmdet_split.sh parte1`, waits for
PARTE 1 TERMINADA, then later runs the same launcher with `parte2`. Both owner
commands are in the present bounded scope; no extra authorization needed.
Assistant scientific execution, interrupted-session retry, within-fold resume,
additional model/seed/backend, installation/external/Git actions are not covered.

### UAV-RTMDET-FIVE-ORTHO-R160-S17 — completed and independently reviewed (2026-10-21)

Operational status COMPLETED_REVIEWED; scientific `PENDING`. The owner completed
both manual sessions:five independent 4+1 source trainings, 30 fixed epochs each,
150 epochs total. All 3242 buildings evaluated exactly once. Original code,
source/input/weight/configuration, scientific reports, checkpoints, predictions,
masks and complete receipts are unchanged. Confidence and ignore-aware mask
match stay 0.5; seed 17, epoch 30, original alpha/noaug/source protocol preserved.

YOLO→RTMDet pooled/global macro F1:0.42357982120034654 → 0.4629138878872848
(delta+0.03933407,+9.29% relative). Weighted F1:0.47073 → 0.49483, balanced
accuracy 0.48518 → 0.49301, equal-source macro F1:0.38561 → 0.40505. Severe recall
0.64068692 → 0.56010568; severe TP 485 → 424, FN 272 → 333(+61), false alerts 597 → 369
(−228). Paired 757 severe cases:347 recognized by both, 77 recovered only by
RTMDet, 138 lost by RTMDet, 195 missed as severe by both. F1 improves in minor,
major, destroyed; destroyed recall falls 0.68013 → 0.60269 despite higher precision.
The earlier YOLO→MobileNet hybrid remains higher in global F1 (0.51657).

Macro F1 improves in 3/5 sources; severe recall in 2/5. Largest severe-recall loss:
Ft.Myers 0.86935 → 0.66834. Four of nine supported severe source/class recall
cells fail the−0.05 floor:Kennedy major, Ft.Myers major/destroyed, Ida destroyed.
Idalia destroyed support 1 remains below that floor and is reported, not ignored.
2/5 registered checks pass (pooled F1 and equal-source F1 floor). Joint goal fails;
no adoption as an overall replacement or automatic KEEP. This does not reject
every RTMDet recipe; one-seed scientific decision stays PENDING for review.

Class-agnostic geometric building misses 69 → 54, foreground IoU 0.79400 → 0.79810,
Dice 0.87292 → 0.87763; class-aware maskAP50–95:0.21378 → 0.26830. Foreground IoU
by true damage class is reported as conditional geometry, not semantic 4-class
pixel IoU. Detection-confidence Brier 0.40018 → 0.31667 and ECE 0.39614 → 0.28629
improve but remain substantial; these are not four-class probability calibration.
All class precision/recall/F1, confusion, source/event/modality, AP/geometry/
calibration details remain in frozen comparison.json and reviewed results.

Observed TRAIN+validation 32200.74696 s=8.94465 h (~8 h 57 min),2.00609x historical
YOLO; inference/scoring/saving 428.04396 s (~7m08 s). This excludes pause and some
startup/checks/saving and is an approximate cross-framework/hardware-load cost
comparison. Same native seed 17 initialization recorded across all 5 models.
Total 24390 optimizer steps independently counted and checked against
the saved AdamW step values; no optimizer state crosses round boundaries.

All five training losses decrease while validation loss worsens after early
minima (epochs 5,5,6,3,7); final validation/minimum ratios 1.57–2.33. Consistent
with overfitting/overconfidence under source shift, not proof of an earlier best
F1. Keep epoch 30; no retrospective checkpoint, stopping or threshold selection
from held-out evaluation sources. Earlier full epoch checkpoints are not retained.

Read-only completed-result reconstruction PASS, including full input/group/source/
weight hashes, per-fold file and mask receipts and all saved-mask predictions/
metrics. Independent stdlib calculations pass 20,615 checks including five
edge-case fixtures, recomputing pooled and every source/event/modality class,
confusion, severe, geometry, calibration and supported-cell checks. Actual five saved
model tensors and AdamW states match recorded digests/step counts/epoch 30/seed 17/
final LR 0.0000125. All 150 epoch histories/counts verify. Five loss plots and 20
frozen RGB/GT/prediction panels inspected; mask panels alone do not encode damage
class correctness. No new training/model forward/final-event read during review.

Confidence assessment: Share with caveats. Known development-source reuse,
annotation-centered crops, one seed, unknown pretraining and incomplete flight/
sequence/perceptual groups limit claims; available registered groups isolate.
Laura stays sealed. No missing verification blocker for this fixed comparison;
no new experiment, seed, threshold, stopping policy, backend or inference authorized.

New English results document; README/registry synchronized. Ignored independent
review code/JSON/Spanish report/contact sheets and local plan/workflow/state
updated. Original frozen science remains untouched; manual permissions consumed
and closed. No versionable data, weights, private/generated images/credentials,
download/install, external request, Git mutation, publication or deployment.
Next: discuss the verified F1/severe-recall/cost tradeoff with Miguel; no launch.
