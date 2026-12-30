# Soft shadows with whole-orthomosaic holdout, seed 17

Experiment: `Y8-UAV-ORTHO-SHADOW-S17`. Scientific decision: **PENDING**.
Owner authorization: 2026-09-27, preparation and manual execution of the first
soft-shadow experiment. All five runs and fixed evaluations are complete.
The 2026-09-28 review below supersedes preparation-only progress statements.
The registered pilot screen fails; no further training is authorized.

## Question and treatment

Can mild coherent shadows improve severe-damage recognition across development
orthomosaics with different illumination, without unacceptable loss of exact
major/destroyed recall or segmentation quality? The earlier within-source
shadow experiment had mixed results: fewer severe misses, but worse
source-averaged macro F1 and segmentation. Its result is preserved; this is a
new comparison under strict source isolation.

Reuse the exact historical `Y8-UAV-A05-SHADOW10-25-R160` transform:

- probability 0.5 per TRAIN appearance;
- a soft half-plane shadow, hard footprint targeting 10–25% of alpha-valid
  building pixels, subject to discrete pixel rounding;
- light transmission 0.70–0.85, direction 0–180 degrees, soft-edge radius
  10/3–20/3 pixels on the 160 px image;
- fixed deterministic draws from the historical variant/seed/epoch/sample
  namespace; no parameter search;
- original polygons, boxes, validity masks and class labels unchanged;
- black alpha-invalid RGB and the existing alpha-aware loss preserved.

The shadow extends coherently onto surrounding valid pixels. The softened
edge means the fraction of pixels changed is not identical to the requested
hard footprint. It may hide roof or debris cues; this remains a hypothesis,
not a benefit inferred from the generated images.

## Controlled comparison

Exactly five new YOLOv8n-seg models, one for each existing whole-orthomosaic
holdout, seed 17. Reuse the five completed ordinary R160 controls only after
checking input hashes, targets, checkpoints, predictions and complete training
arguments. No new control training. No flips, rotation, resampling, bootstrap,
loss change, margin change or other augmentation is combined with shadows.

Use the original 3,242 development buildings and original five folds. Every
building, source, flight/sequence surrogate and duplicate group remains in
one role per fold. The audit rechecks these boundaries. No fold is regenerated.
Hurricane Laura stays sealed. Three Ian sources mean this is a development
orthomosaic comparison, not an unseen-hurricane test in every fold.

Training: same local initial weights, CPU, batch 16, workers 0, native ordinary
sampling without replacement, 30 epochs, deterministic setup and optimizer
arguments. Log actual sample order and optimizer updates. Use final epoch 30
and confidence 0.50, mask IoU 0.50; do not choose a checkpoint or threshold on
the held-out orthomosaic. Validation is unaugmented and bit-identical to control.

The inherited severe-priority screen is fixed before outcomes:

- pooled binary severe recall must improve and dangerous false negatives
  must not increase;
- equal-orthomosaic macro F1 may decrease by no more than 0.01 absolute;
- exact major/destroyed recall in source/class cells with at least 20 examples
  may decrease by no more than 0.05 absolute;
- Idalia's single destroyed example is descriptive, not a decisive cell.

Report pooled and source-averaged F1, weighted F1, balanced accuracy, full
per-class metrics, confusion matrices, severe misses, source/event/UAV slices,
detection-confidence calibration, segmentation metrics, coverage, missed
buildings and training/validation loss curves. The severe endpoint includes
mask matching; do not substitute crop-alert OR recall. No KEEP from this pilot.

## Preparation and execution safeguards

Audit all 3,242 inputs at epochs 0, 7 and 29 (9,726 renders), all 97,260
registered parameter draws, and the same 50 prior representative samples.
Check unchanged labels/validity, bounded darkening, deterministic output and
the actual YOLO TRAIN/VAL loaders without loading a model. The visual sample
comes from prior error review and is not a prevalence estimate. Freeze source
and evidence hashes after tests and visual review.

Each manual invocation allows at most five hours including checks, training,
evaluation and reporting. The estimate is roughly 4–5 hours of training plus
checks/evaluation, based on prior five-fold runs; shadow overhead is not yet
measured in a scientific run. The window may leave unstarted folds or pending
evaluations. Repeating the same command verifies and reuses completed work.
An incomplete training is stopped for review, never automatically retrained or
resumed. No automatic next seed, rotation experiment or external action.

```bash
/bin/bash "/path/to/research-workspace/scripts/run_yolov8_uav_orthomosaic_shadow_seed17.sh"
```

All generated inputs, checkpoints, individual predictions, logs and visual
evidence remain ignored under
`outputs/local_context/yolov8_uav_orthomosaic_shadow_seed17/`.
`estado_es.md` records progress and `resultado_es.md` is created after all five
fixed evaluations. This command uses existing dependencies and weights only.

## Files

Configuration, launcher, runtime, trainer, audit, report and tests use the
`yolov8_uav_orthomosaic_shadow` prefix. Historical scientific implementations
are reused without editing. The formal registry and ignored local continuity
files record this new authorization. The next decision after results is
Miguel's review before any seed-29 confirmation or rotation preparation.

## Preparation verified — 2026-09-27

Ready for the already authorized manual launch. All 18 new execution/report/
randomness tests and 5 alpha-validity tests pass. The model-free preflight
verifies 9,726 unique input files, 3,242 original target masks, all five
ordinary controls, source/group isolation and all 3,242 held-out tensors
bit-exact to the control. The native 30-epoch sample schedules and planned
6,672 optimizer updates will also be checked during training. All 111 frozen
source/evidence hashes are intact.

9,726 renders and 97,260 parameter draws pass; all 50 examples across five
visual sheets were inspected. Across the three audited epochs, changed valid
pixel fractions are 14.55% no damage, 14.70% minor, 15.24% major and 16.16%
destroyed; mean absolute RGB changes are 3.29, 3.25, 3.41 and 3.65/255. These
are transform-integrity diagnostics including unaugmented appearances, not
model performance. No label correctness is certified. Scientific models,
training epochs and new inference calls during preparation: zero.

New files:

- `configs/yolov8_uav_orthomosaic_shadow_seed17.json`
- `scripts/run_yolov8_uav_orthomosaic_shadow_seed17.sh`
- `scripts/run_yolov8_uav_orthomosaic_shadow_seed17.py`
- `scripts/yolov8_uav_orthomosaic_shadow_runtime.py`
- `scripts/yolov8_uav_orthomosaic_shadow_trainer.py`
- `scripts/audit_yolov8_uav_orthomosaic_shadow.py`
- `scripts/report_yolov8_uav_orthomosaic_shadow_seed17.py`
- `tests/test_yolov8_uav_orthomosaic_shadow_seed17.py`
- this scientific record.

Updated: UAV experiment registry and four ignored local continuity files
(advisor context, execution plan, workflow and candidate state). All prior
scientific code/configuration/results are preserved. No Git mutation, network
action, installation, publication or deployment. Generated images, manifests,
logs and all future models remain ignored.

## Completed pilot reviewed — 2026-09-28

Five seed 17 trainings and five fixed evaluations completed in one invocation:
150 epochs, 160 checkpoint hashes and 6,672 optimizer updates verified.
Training took 252.38 minutes; the whole invocation took 254.16 minutes.
The paired evaluation contains the same 3,242 development buildings, including
757 severe cases. Both models use epoch 30, confidence 0.50 and mask IoU 0.50.

| Metric | Ordinary R160 | R160 + shadows |
|---|---:|---:|
| Pooled macro F1 | 0.42358 | 0.41859 |
| Equal-source macro F1 | 0.38561 | 0.38318 |
| Weighted F1 | 0.47073 | 0.46043 |
| Balanced accuracy | 0.48518 | 0.48524 |
| Mask-matched binary severe recall | 0.64069 | 0.67635 |
| Severe false negatives | 272 | 245 |
| Exact major recall | 0.31957 | 0.26522 |
| Exact destroyed recall | 0.68013 | 0.76431 |
| Ignore-aware mean IoU | 0.64033 | 0.63772 |
| Ignore-aware foreground mean IoU | 0.79400 | 0.78941 |
| Ignore-aware Dice | 0.87292 | 0.86839 |
| Building coverage | 0.97872 | 0.97409 |
| Missed-building rate | 0.02128 | 0.02591 |
| Unmatched buildings, all classes | 69 | 84 |

The net severe gain is 27 buildings: 84 previously missed cases are recovered
and 57 previously recognized cases are lost. There are 428 recognized by both
and 188 missed by both. This differs from correctly distinguishing the two
severe classes. In particular, Kennedy major cases classified as destroyed
increase from 58 to 97: these remain binary severe successes but exact-class
errors. No endpoint is substituted after observing outcomes.

| Held-out source | Macro F1: control → shadows | Severe recall: control → shadows |
|---|---:|---:|
| Kennedy Green | 0.29608 → 0.24529 | 0.68182 → 0.68636 |
| San Carlos | 0.42561 → 0.43045 | 0.50000 → 0.57812 |
| Ft Myers | 0.51427 → 0.52613 | 0.86935 → 0.86935 |
| Ida | 0.38244 → 0.43423 | 0.48649 → 0.57297 |
| Idalia | 0.30967 → 0.27980 | 0.32000 → 0.32000 |

The primary severe recall, severe false-negative count and equal-source F1
floor pass. Two supported exact-major cells fail the preregistered maximum
five-percentage-point decline: Kennedy 70/196 → 31/196 (35.71% → 15.82%) and
Idalia 5/24 → 2/24 (20.83% → 8.33%). Idalia destroyed remains descriptive with
only one example. Full per-class precision/recall/F1/IoU, confusion matrices,
event/UAS slices and detection calibration are preserved in the original
ignored summary. Detection-confidence ECE worsens 0.39614 → 0.40878 and Brier
0.40018 → 0.41231; these are diagnostic, not calibrated four-class probabilities.

All training/validation loss values are finite. Training losses decrease,
while segmentation validation loss rises in every fold after its early low.
This also occurs in the paired controls; shadows have not resolved the
generalization gap. The pattern is consistent with overfitting/source shift,
not proof of its cause. It does not demonstrate validation convergence to zero.
No earlier checkpoint, threshold or stopping epoch is retrospectively chosen.

**Registered screen: FAIL_REGISTERED_CRITERIA. Scientific decision: PENDING;
KEEP false. Recommendation: do not adopt this exact profile or prioritize a
second seed.** Miguel reviews the completed tradeoff before any further
candidate is prepared or executed. Historical shadow and flips decisions
are unchanged. This single seed on five repeatedly used development sources
does not establish unseen-disaster generalization or statistical significance.

Review verification: all 111 frozen source/evidence hashes, 9,726 unique input
files, 3,242 original masks, five controls and complete cached candidate
evaluations verified. Source/group isolation and unchanged held-out tensors
pass. Complete pooled/source/event/UAS/calibration metrics reproduce; separate
classification counts and registered guardrails agree. All original run and
report artifacts remain unchanged. Review code blocks training and inference.
The existing 18 execution tests and five alpha tests passed during preparation;
this review uses actual completed artifacts and does not change model code.

Local additive evidence is under the experiment's ignored output directory:
`review_completed_shadow.py`, `postrun_review.json`, `visual_review.json` and
`revision_es.md`. Representative visuals use the same 50 examples, original
binary target outlines and cached proposal boxes; predicted mask pixels are
unavailable and mask IoUs come from the frozen evaluation. This selected
error-review sample cannot estimate prevalence or certify label correctness.

Review changes are limited to this record, the UAV registry and ignored
review/continuity files. No new seed, candidate, model, inference, data split,
loss, threshold, external service, Git operation or final-event read occurred.
