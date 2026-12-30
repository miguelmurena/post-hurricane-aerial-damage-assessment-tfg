# YOLOv8 UAV R160 and flips five-seed confirmation

## Status

**Preparation ID:** `Y8-UAV-R160-FLIPS-FIVE-SEED-CONFIRMATION-PREP-v1`
**Prepared:** 2026-08-31
**Last updated:** 2026-09-01
**Result:** `PASS — R160 KEEP; FLIPS REJECT; OWNER PIPELINE FREEZE COMPLETE`
**Scientific training authorization:** none; all six one-shot runs are closed

Miguel closed `Y8-UAV-A07-GAUSSIAN-R160` as an operational `REJECT` and
requested preparation, without training, of the final seed-59/71 confirmation
for provisional R160 and exact H/V flips. Gaussian retains its formal
one-seed result `NEEDS FULL DATA — LARGE DETERIORATION`; the operational
closure means it receives no later seed and remains outside the pipeline.

## Why six future runs are required

The two scientific questions use different paired controls:

1. R160 must be compared with B00-96 at the same seed.
2. Flips must be compared with unaugmented R160 at the same seed.

Therefore seeds 59 and 71 require this frozen order:

1. B00 seed 59;
2. R160 seed 59;
3. R160 + flips H/V seed 59;
4. B00 seed 71;
5. R160 seed 71;
6. R160 + flips H/V seed 71.

B00 is a required reference, not a new candidate. Omitting it would confound
the R160 effect with between-seed training variation.

## Frozen design

All six future runs use YOLOv8n-seg, 30 epochs, CPU, batch 16, AMP disabled,
deterministic execution, all 30 checkpoints, and the registered 19 confidence
thresholds. B00 uses the existing 96 px dataset. R160 and flips use the same
existing 160 px dataset. Flips remain independent exact horizontal and vertical
reflections with probability 0.5 per axis, applied only to TRAIN; VALIDATION
remains clean.

The existing seeds 17/29/43 and every source artifact are frozen by hash.
The same 3,242 building cases and 2,270 TRAIN / 972 VALIDATION roles are
retained. Miguel previously chose not to rebuild the within-known-source
split. Consequently, these comparisons do not demonstrate transfer to an
unseen orthomosaic, region, or disaster event.

## Confirmation rule fixed before seeds 59/71

Each candidate is evaluated on the five paired seeds 17/29/43/59/71. `KEEP`
requires every registered condition:

- mean equal-source macro-F1 improvement of at least 0.01;
- a two-sided paired 95% Student-t interval entirely above zero;
- no source with a mean macro-F1 drop greater than 0.02;
- mean `major damage` and `destroyed` recall drops no greater than 0.05;
- the primary improvement remains positive after removing each seed in turn;
- the equal-source improvement remains positive after removing each source in
  turn.

The last two checks operationalize the existing requirement that a result
must not be driven by one seed or one source. This is deliberately
conservative because the three-seed flips gain is currently concentrated in
Idalia. If any check fails, that treatment is `REJECT` for the confirmed
pipeline rather than `KEEP`.

## Cost and safety

Historical training means project approximately 409.5 training-only minutes
for all six future runs; evaluation of 180 checkpoints adds wall time. This
estimate is descriptive only and authorizes no computation.

The zero-training preflight passed all six proposed configurations:

| Check | Result |
|---|---:|
| Proposed runs | 6 |
| Inputs checked per run | 3,242 |
| TRAIN / VALIDATION per run | 2,270 / 972 |
| Models loaded | 0 |
| Epochs started | 0 |
| Candidate metrics computed | 0 |
| Hurricane Laura references / source reads | 0 / 0 |
| Future output locations already occupied | 0 |

The design was initially prepared from existing timing and full-run evidence.
Miguel subsequently authorized exactly one new metric-blind R160 timing epoch,
described below.

## R160 seed-59 timing result

On 2026-08-30, exactly one temporary CPU epoch of unaugmented R160 was run with
seed 59 on the unchanged 2,270 TRAIN / 972 VALIDATION roles. This was a timing
run only: its checkpoint is isolated from the future scientific destination,
cannot be reused, and no quality metric printed automatically by the trainer
was extracted, interpreted, or used.

The measured epoch duration, including validation and checkpoint writing, was
95.854 seconds. This projects to 47.927 training minutes for one 30-epoch R160
run. Total observed wall time was 127.493 seconds because Ultralytics performed
an additional final validation after training; that extra validation is not
multiplied in the 30-epoch training projection.

Combining the fresh R160 projection with the registered historical training
means for B00 and flips gives 304.43 training-only minutes for all six future
runs, approximately 5 hours 4 minutes. This replaces neither the conservative
pre-timing context of 409.54 minutes nor the need to budget the complete
checkpoint evaluation stage; actual total wall time will be longer. The timing
result is therefore a planning estimate, not scientific evidence.

All safety checks passed: one epoch/checkpoint, zero augmentation, unchanged
population and roles, no other condition or seed, no scientific evaluation,
and Hurricane Laura at zero references and zero source reads. The one-shot
timing permission is consumed.

## B00 seed-59 scientific result

Miguel subsequently authorized the first scientific run only: B00 seed 59,
30 epochs. B00 is the paired 96 px reference for the future R160 seed-59
comparison; it uses zero augmentation, CPU, batch 16, deterministic execution,
AMP disabled, no early stopping, all 30 checkpoints and the registered 570
checkpoint-threshold evaluations. This reference run cannot by itself produce
a pipeline `KEEP` or `REJECT` decision.

A broader six-run authorization record found locally was explicitly
superseded before any model or epoch because Miguel narrowed the current scope
to B00 first and only. The broad runner is therefore fail-closed. R160 seed 59,
flips seed 59, every seed-71 run, retry, split remapping and final-event access
remain unauthorized.

The B00 one-shot preflight passed over all 3,242 cases with the unchanged 2,270
TRAIN / 972 VALIDATION roles, zero augmentation, model 0, epochs 0, scientific
metrics 0 and Hurricane Laura 0/0. The authorized run then completed exactly
30 epochs, retained all 30 epoch checkpoints and evaluated all 570 registered
checkpoint-threshold pairs. The registered rule selected epoch 23 at confidence
0.65; Ultralytics `best.pt` was not used as the authoritative selection.

Training took 25.9095 minutes. Fresh inference over the checkpoint grid took
311.582 seconds (5.193 minutes) in addition to training, for approximately
31.10 minutes across those two measured stages. The selected pooled metrics
are:

| Metric | Value |
|---|---:|
| Macro F1 | 0.61457 |
| Weighted F1 | 0.63098 |
| Balanced accuracy | 0.62196 |
| Combined major + destroyed recall | 0.68860 |
| Dangerous false negatives | 71 |

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| No damage | 0.75278 | 0.74286 | 0.74779 | 455 |
| Minor damage | 0.49817 | 0.47059 | 0.48399 | 289 |
| Major damage | 0.46528 | 0.48551 | 0.47518 | 138 |
| Destroyed | 0.71717 | 0.78889 | 0.75132 | 90 |

All 16 scientific exit checks pass, including the frozen manifest, unchanged
evaluation targets, zero augmentation, alpha-validity adapter, complete
source/event/class reporting and dangerous-false-negative audit. Hurricane
Laura remained at zero references and zero source reads. The evidence remains
limited to paired comparison within five known sources; it does not establish
generalization to an unseen source, region or event.

B00 is only the paired control needed for the R160 seed-59 comparison,
so this result has no individual `KEEP` or `REJECT` decision. Its one-shot
authorization is consumed and repeat is blocked. Miguel subsequently reviewed
the result by separately authorizing R160 seed 59. Flips seed 59, all seed-71
runs and every retry remain unrun and unauthorized.

## R160 seed-59 scientific result

Miguel authorized exactly the second scientific run in the frozen order:
unaugmented R160 seed 59 for 30 epochs, paired against the completed B00 seed-59
control. It used the existing 160 px dataset, CPU, batch 16, AMP disabled,
deterministic execution, no early stopping, zero augmentation, all 30 epoch
checkpoints and all 570 registered checkpoint-threshold evaluations.

The authorization did not include B00 repetition, flips, seed 71, retry,
another candidate, split rebuilding, external services or Hurricane Laura. It
was consumed immediately before the first model load and is now closed.

The zero-epoch preflight passed with:

| Check | Result |
|---|---:|
| Cases | 3,242 |
| TRAIN / VALIDATION | 2,270 / 972 |
| B00 seed-59 paired control | complete and hash-verified |
| Models loaded | 0 |
| Epochs started | 0 |
| Augmentation | none |
| Hurricane Laura references / source reads | 0 / 0 |
| Flips / seed 71 / retry authorized | no / no / no |

The run then completed exactly 30 epochs and retained 30 checkpoints. Fresh
inference evaluated all 570 checkpoint-threshold pairs. The registered rule
selected epoch 26 at confidence 0.60; Ultralytics `best.pt` was not used as the
authoritative selection. Training took 45.9478 minutes and fresh checkpoint
evaluation took 556.199 seconds (9.270 minutes), approximately 55.22 minutes
across those two measured stages. This was below the 65.658-minute planning
estimate.

The paired seed-59 result against B00 is:

| Metric | R160 | Delta versus B00 |
|---|---:|---:|
| Equal-source macro F1 | 0.55582 | +0.06912 |
| Pooled macro F1 | 0.65448 | +0.03991 |
| Weighted F1 | 0.67012 | +0.03914 |
| Balanced accuracy | 0.65887 | +0.03691 |
| Combined major + destroyed recall | 0.74561 | +0.05702 |
| Dangerous false negatives | 58 | -13 |

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| No damage | 0.76458 | 0.80659 | 0.78503 | 455 |
| Minor damage | 0.57021 | 0.46367 | 0.51145 | 289 |
| Major damage | 0.57778 | 0.56522 | 0.57143 | 138 |
| Destroyed | 0.70588 | 0.80000 | 0.75000 | 90 |

Every known source has a positive macro-F1 delta: Kennedy +0.04814, San
Carlos +0.06119, Ft Myers +0.00730, Louisiana DIV-01 +0.16325 and
Steinhatchee +0.06571. Major-damage recall improves +0.07971 and destroyed
recall +0.01111. The principal counter-signals are a small minor-damage recall
drop of -0.00692 and modest segmentation decreases: building coverage
-0.01132, Dice -0.00684 and foreground mean IoU -0.00344. Mask mAP50-95
improves +0.00360. These counter-signals remain part of the confirmation
evidence rather than being hidden by the stronger classification result.

All 16 scientific checks pass. The run preserved the 3,242-case population,
the 2,270 TRAIN / 972 VALIDATION roles, all 20 validation source-class cells,
zero augmentation and zero cross-role identity groups. Hurricane Laura had
zero references and zero source reads. The two published report hashes match
the terminal handoff.

R160 seed 59 adds the fourth paired R160 seed but cannot produce the final
five-seed `KEEP`/`REJECT` by itself. Seed 71 and the rest of the fixed sequence
remain necessary and separately gated. Therefore the individual pipeline
decision remains `NONE_FIVE_SEED_CONFIRMATION_INCOMPLETE`, provisional R160 is
unchanged. Miguel reviewed this result and separately authorized only flips
seed 59 as the third run in the frozen order.

## Flips seed-59 scientific authorization and preflight

The authorized treatment uses the same R160 inputs and seed 59 as its completed
paired control. Each TRAIN sample receives independent exact horizontal and
vertical Bernoulli draws with probability 0.5 per axis, producing identity, H,
V or H+V states without interpolation. VALIDATION remains unaugmented. The
hypothesis is that exact reflections reduce orientation shortcuts without
clipping targets or discarding building evidence.

The authorization covers exactly 30 epochs, all 30 checkpoints and all 570
registered checkpoint-threshold evaluations. It does not cover an R160 or B00
rerun, seed 71, retry, another candidate, split rebuilding, external services
or Hurricane Laura. A single seed cannot change the pipeline decision, and
even the fourth flips seed remains `PENDING` until the registered seed-71 pair
is complete.

The no-training preflight passed:

| Check | Result |
|---|---:|
| Cases | 3,242 |
| TRAIN / VALIDATION | 2,270 / 972 |
| R160 seed-59 paired control | complete and hash-verified |
| Models loaded | 0 |
| Epochs started | 0 |
| H / V flip probability | 0.5 / 0.5, independent |
| Augmentation scope | TRAIN only; VALIDATION none |
| Hurricane Laura references / source reads | 0 / 0 |
| Seed 71 / retry authorized | no / no |

The three completed flips runs at seeds 17/29/43 average 46.075 minutes of
training and 9.316 minutes of fresh checkpoint-grid evaluation. The planning
estimate for seed 59 is therefore about 55.391 minutes across those stages.
This is descriptive evidence only; the run will record its actual wall time.

## Flips seed-59 scientific result

The one-shot run completed exactly 30 epochs, retained all 30 checkpoints and
evaluated all 570 registered checkpoint-threshold pairs. The registered rule
selected epoch 30 at confidence 0.50. Training took 48.0264 minutes. All 17
scientific checks pass, including the registered TRAIN-only augmentation,
clean VALIDATION, frozen population and targets, complete source/class metrics,
dangerous-false-negative audit and the Hurricane Laura seal at 0/0.

Compared with the paired R160 seed-59 control:

| Metric | Flips | Delta versus R160 |
|---|---:|---:|
| Equal-source macro F1 | 0.56323 | +0.00741 |
| Pooled macro F1 | 0.66063 | +0.00615 |
| Weighted F1 | 0.66839 | -0.00173 |
| Balanced accuracy | 0.65657 | -0.00230 |
| Combined major + destroyed recall | 0.66667 | -0.07895 |
| Dangerous false negatives | 76 | +18 |
| Building coverage | 0.98148 | +0.03704 |
| Ignore-aware Dice | 0.91443 | +0.03475 |
| Foreground mean IoU | 0.86010 | +0.03298 |
| Ignore-aware mask mAP50-95 | 0.44736 | +0.02103 |

The primary classification gain is positive but small. Three of five sources
improve; San Carlos falls -0.04216 and Louisiana DIV-01 -0.03359, while
Steinhatchee gains +0.08458. The main safety counter-signal is `major damage`:
precision rises from 0.57778 to 0.60185, but recall falls from 0.56522 to
0.47101 (-0.09420), F1 falls from 0.57143 to 0.52846, and dangerous false
negatives rise by 18. `Destroyed` recall remains 0.80000 and its F1 rises to
0.80899. Minor-damage recall rises from 0.46367 to 0.58824.

The four-seed interim over 17/29/43/59 is informative but not decisive. The
primary delta is positive in all four seeds and averages +0.01894. Mean
major/destroyed recall deltas are +0.01812/+0.01389 and dangerous false
negatives average -3 versus R160. However, the seed-59 severe-class reversal
shows instability. Mean source deltas are positive for Kennedy, San Carlos and
Steinhatchee, mildly negative for Ft Myers (-0.00315) and Louisiana (-0.00549),
and the largest contribution remains concentrated in Steinhatchee (+0.09302).
Mean coverage, Dice and foreground mean IoU remain slightly negative across
four seeds despite the strong seed-59 improvement.

The registered confirmation rule requires exactly five paired seeds and its
95% interval and robustness checks are therefore not evaluated early. The
decision remains `PENDING_SEED71_NO_FOUR_SEED_KEEP_OR_REJECT`; R160 without
flips remains the provisional pipeline. The flips seed-59 permission is
consumed and does not authorize a repeat or any seed-71 run.

## B00 seed-71 scientific authorization and preflight

Miguel reviewed the flips seed-59 result and separately authorized only the
fourth run in the frozen order: B00 seed 71 for exactly 30 epochs. This is the
96 px zero-augmentation paired reference required before R160 seed 71 can be
compared at the same seed. It is not a new candidate and cannot produce an
individual pipeline `KEEP` or `REJECT`.

The one-shot scope is CPU, batch 16, AMP disabled, deterministic execution,
no early stopping, all 30 epoch checkpoints and the registered 570
checkpoint-threshold evaluations. The permission does not include R160 seed
71, flips seed 71, any retry, another seed or candidate, split rebuilding,
external services or Hurricane Laura. It is consumed immediately before the
first model load; a failure must be returned to Miguel and does not authorize
a rerun.

The zero-epoch preflight passed:

| Check | Result |
|---|---:|
| Cases | 3,242 |
| TRAIN / VALIDATION | 2,270 / 972 |
| Completed future runs | 3 / 6 |
| Seed-59 authorization/summary/handoff artifacts | 9, all hash-verified |
| Models loaded | 0 |
| Epochs started | 0 |
| Augmentation | none |
| Hurricane Laura references / source reads | 0 / 0 |
| R160 / flips seed 71 / retry authorized | no / no / no |

The conservative historical estimate is 58.213 training minutes plus 10.642
minutes for fresh checkpoint-grid evaluation, approximately 68.855 minutes
across those two stages. This is planning information, not scientific
evidence. The exact next action is the one-shot B00 seed-71 terminal command;
after its handoff Miguel must review the reference before any separate R160
seed-71 authorization.

## B00 seed-71 scientific result

The one-shot run completed exactly 30 epochs, retained all 30 checkpoints and
evaluated all 570 registered checkpoint-threshold pairs. The registered rule
selected epoch 28 at confidence 0.65; Ultralytics `best.pt` was not used for
the authoritative selection. Training took 25.9354 minutes.

The selected pooled metrics are:

| Metric | Value |
|---|---:|
| Macro F1 | 0.64360 |
| Weighted F1 | 0.65572 |
| Balanced accuracy | 0.62621 |
| Combined major + destroyed recall | 0.61842 |
| Dangerous false negatives | 87 |

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| No damage | 0.72710 | 0.81978 | 0.77066 | 455 |
| Minor damage | 0.52015 | 0.49135 | 0.50534 | 289 |
| Major damage | 0.55357 | 0.44928 | 0.49600 | 138 |
| Destroyed | 0.87013 | 0.74444 | 0.80240 | 90 |

All 16 scientific checks pass, including the frozen manifest and targets,
zero augmentation, alpha-validity adapter, complete metrics, dangerous-FN
audit and Laura at 0 references / 0 reads. The summary hash matches the
terminal handoff.

B00 remains a reference rather than a candidate. A descriptive comparison
with B00 seed 59 shows macro F1 +0.02903 and balanced accuracy +0.00425, but
combined major/destroyed recall -0.07018 and 16 more dangerous false
negatives. Those seed-to-seed changes are not a treatment effect; they are
the reason R160 seed 71 must be compared with this exact paired control.

The B00 authorization is consumed, repeat is blocked and 4/6 prepared future
runs are complete. No pipeline decision follows from B00 alone. Miguel then
reviewed this reference and separately authorized R160 seed 71.

## R160 seed-71 scientific authorization and preflight

Miguel authorized exactly the fifth run in the frozen order: R160 seed 71 for
30 epochs, paired against the completed B00 seed-71 reference. The run keeps
the existing 160 px dataset, CPU, batch 16, AMP disabled, deterministic
execution, zero augmentation, no early stopping, all 30 checkpoints, and all
570 registered checkpoint-threshold evaluations.

The zero-epoch preflight passed:

| Check | Result |
|---|---:|
| Cases | 3,242 |
| TRAIN / VALIDATION | 2,270 / 972 |
| Completed future runs before execution | 4 / 6 |
| B00 seed-71 config / summary / handoff | present and hash-verified |
| Models loaded | 0 |
| Epochs started | 0 |
| Augmentation | none |
| Hurricane Laura references / source reads | 0 / 0 |
| Flips seed 71 / retry authorized | no / no |

The timing estimate remains 47.927 minutes for training plus 17.731 minutes
for fresh checkpoint-grid evaluation, approximately 65.658 minutes total.
This is planning information only. The one-shot permission is consumed
immediately before the first model load; failure does not authorize retry.
After the run, the fixed five-seed R160 rule is aggregated from seeds
17/29/43/59/71 without additional model loading or training. Any resulting
`KEEP` or `REJECT` is a scientific R160-vs-B00 decision that still requires
Miguel's review before changing the pipeline. Flips seed 71, another run,
split changes, external services, and Hurricane Laura remain unauthorized.

## R160 seed-71 scientific result and five-seed decision

The one-shot R160 seed-71 run completed all 30 epochs, retained all 30
checkpoints and evaluated all 570 registered checkpoint-threshold pairs. The
registered rule selected epoch 28 at confidence 0.75; Ultralytics `best.pt`
was not used for authoritative selection. Training took 51.1471 minutes. All
16 scientific checks pass and Laura remains at 0 references / 0 source reads.

Against the paired B00 seed-71 control, equal-source macro F1 improves
+0.02195, pooled macro F1 +0.01940, weighted F1 +0.02322 and balanced
accuracy +0.01828. Major recall is unchanged, destroyed recall improves
+0.07778 and dangerous false negatives fall 87 to 84. The per-seed source
signal is mixed only for Ft Myers (-0.03433); the other four sources improve.
Segmentation is mixed: building coverage, Dice and foreground mean IoU change
-0.04424/-0.03537/-0.02885, while ignore-aware mask mAP50-95 improves
+0.04545.

The frozen five-seed R160-vs-B00 rule produces `KEEP`. Mean paired
equal-source macro F1 delta is +0.04617 with a 95% Student-t interval
[+0.02491, +0.06743]. All five mean source deltas are positive, from +0.01960
to +0.06393; the result remains positive after removing any one seed or any
one source. Mean major/destroyed recall deltas are +0.00435/+0.04667 and
dangerous false negatives fall by 3.8 on average. All eight confirmation
checks pass.

This is the formal scientific `KEEP` for R160 over B00 within the five known
sources. It is not evidence of unseen-source, unseen-region or unseen-event
generalization. Miguel reviewed this result and authorized the final prepared
comparison, Flips seed 71, while leaving final pipeline freezing for the joint
review. At that review gate, the R160 seed-71 permission was consumed, repeat
was blocked, and 5/6 prepared future runs were complete; the final run and
aggregate Flips decision are recorded below.

## Flips seed-71 scientific authorization, preflight and result

Miguel authorized exactly the sixth and final prepared run:
`Y8-UAV-A01-FLIPS-HV-R160` seed 71 for 30 epochs. It is paired only against
the completed R160 seed-71 control. Independent exact horizontal and vertical
reflections retain probability 0.5 per axis and apply only to TRAIN;
VALIDATION remains clean. CPU, 160 px input, batch 16, AMP off, deterministic
execution, no early stopping, 30 checkpoints and the 570 registered
checkpoint-threshold pairs remain frozen.

The zero-epoch preflight passes all 3,242 cases with the exact 2,270 TRAIN /
972 VALIDATION roles. All required prior configurations, summaries, the R160
seed-71 handoff and the R160 five-seed `KEEP` report match their registered
SHA-256 values. Models loaded: 0; epochs started: 0; Laura references/reads:
0/0. The planning estimate is 46.075 minutes for training and 55.391 minutes
including fresh checkpoint evaluation.

The one-shot permission was consumed before the first model load. The run
completed all 30 epochs, retained all 30 checkpoints and evaluated all 570
registered checkpoint-threshold pairs. The rule selected epoch 25 at
confidence 0.50. Training took 92.7100 minutes. All 17 scientific checks pass
and Laura remains at 0 references / 0 source reads.

Against paired R160 seed 71, equal-source macro F1 improves +0.01637, pooled
macro F1 +0.01954, weighted F1 +0.00826 and balanced accuracy +0.04333.
Major recall improves +0.11594, destroyed recall is unchanged and dangerous
false negatives fall 84 to 61. Building coverage, Dice, foreground mean IoU
and mask mAP50-95 improve +0.04733/+0.04268/+0.03930/+0.02272. Four of five
sources improve, while Kennedy falls -0.06632.

The frozen five-seed flips-vs-R160 rule produces `REJECT`. Its mean paired
equal-source macro F1 delta is positive at +0.01843, but the 95% Student-t
interval [-0.00061, +0.03747] crosses zero. This is the only failed registered
condition; seven of eight checks pass. Mean major/destroyed recall deltas are
+0.03768/+0.01111, dangerous false negatives fall by 7.0 on average and all
registered segmentation deltas are favorable. The positive signals are
retained as evidence, but they cannot override the rule after observing the
result. The strongest source contribution remains Steinhatchee (+0.08491),
while Kennedy and Ft Myers have small negative five-seed means.

All six prepared runs are now complete. The formal decisions are `R160 KEEP`
versus B00 and `FLIPS REJECT` versus R160 within the five known sources. Miguel
subsequently froze the development pipeline with R160 and without flips under
`Y8-UAV-PREPROCESSING-FREEZE-v1`. No retry, additional seed, candidate, split
change, external service or final-event access is authorized.

## Reproduction and next gate

- Frozen configuration:
  `configs/yolov8_uav_r160_flips_five_seed_confirmation.json`
- No-training validator:
  `scripts/prepare_yolov8_uav_r160_flips_five_seed_confirmation.py`
- Timing authorization:
  `configs/yolov8_uav_r160_confirmation_timing.json`
- Fail-closed timing runner:
  `scripts/run_yolov8_uav_r160_confirmation_timing.py`
- Sanitized timing result:
  `reports/yolov8_uav/Y8-UAV-R160/timing_seed59_epoch.json`
- Automated checks:
  `tests/test_yolov8_uav_r160_flips_five_seed_confirmation.py`
  and `tests/test_yolov8_uav_r160_confirmation_timing.py`
- B00 seed-59 scientific authorization:
  `configs/yolov8_uav_b00_seed59_scientific.json`
- One-shot B00 scientific runner:
  `scripts/run_yolov8_uav_b00_seed59_scientific.py`
- B00 scientific gate tests:
  `tests/test_yolov8_uav_b00_seed59_scientific.py`
- B00 sanitized summary:
  `reports/yolov8_uav/Y8-UAV-B00/seed59/summary.json`
- B00 terminal handoff:
  `reports/yolov8_uav/Y8-UAV-B00/seed59/handoff.json`
- R160 seed-59 scientific authorization:
  `configs/yolov8_uav_r160_seed59_scientific.json`
- One-shot R160 seed-59 scientific runner:
  `scripts/run_yolov8_uav_r160_seed59_scientific.py`
- R160 seed-59 scientific gate tests:
  `tests/test_yolov8_uav_r160_seed59_scientific.py`
- R160 sanitized summary:
  `reports/yolov8_uav/Y8-UAV-R160/seed59/summary.json`
- R160 paired comparison:
  `reports/yolov8_uav/Y8-UAV-R160/seed59/comparison_to_b00_seed59.json`
- R160 terminal handoff:
  `reports/yolov8_uav/Y8-UAV-R160/seed59/handoff.json`
- Flips seed-59 scientific authorization:
  `configs/yolov8_uav_flips_seed59_scientific.json`
- One-shot flips seed-59 scientific runner:
  `scripts/run_yolov8_uav_flips_seed59_scientific.py`
- Flips seed-59 scientific gate tests:
  `tests/test_yolov8_uav_flips_seed59_scientific.py`
- Flips seed-59 sanitized summary and comparison:
  `reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/seed59/summary.json` and
  `reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/seed59/comparison_to_r160_seed59.json`
- Four-seed interim:
  `reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/four_seed_interim.json`
- B00 seed-71 scientific authorization:
  `configs/yolov8_uav_b00_seed71_scientific.json`
- One-shot B00 seed-71 runner:
  `scripts/run_yolov8_uav_b00_seed71_scientific.py`
- B00 seed-71 gate tests:
  `tests/test_yolov8_uav_b00_seed71_scientific.py`
- B00 seed-71 sanitized summary:
  `reports/yolov8_uav/Y8-UAV-B00/seed71/summary.json`
- B00 seed-71 terminal handoff:
  `reports/yolov8_uav/Y8-UAV-B00/seed71/handoff.json`
- R160 seed-71 scientific authorization:
  `configs/yolov8_uav_r160_seed71_scientific.json`
- One-shot R160 seed-71 runner:
  `scripts/run_yolov8_uav_r160_seed71_scientific.py`
- R160 seed-71 gate tests:
  `tests/test_yolov8_uav_r160_seed71_scientific.py`
- R160 seed-71 sanitized summary and paired comparison:
  `reports/yolov8_uav/Y8-UAV-R160/seed71/summary.json` and
  `reports/yolov8_uav/Y8-UAV-R160/seed71/comparison_to_b00_seed71.json`
- R160 seed-71 terminal handoff:
  `reports/yolov8_uav/Y8-UAV-R160/seed71/handoff.json`
- R160 five-seed confirmation:
  `reports/yolov8_uav/Y8-UAV-R160/five_seed_confirmation.json`
- Flips seed-71 scientific authorization:
  `configs/yolov8_uav_flips_seed71_scientific.json`
- One-shot flips seed-71 runner:
  `scripts/run_yolov8_uav_flips_seed71_scientific.py`
- Flips seed-71 gate tests:
  `tests/test_yolov8_uav_flips_seed71_scientific.py`
- Flips seed-71 sanitized summary and paired comparison:
  `reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/seed71/summary.json` and
  `reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/seed71/comparison_to_r160_seed71.json`
- Flips seed-71 terminal handoff:
  `reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/seed71/handoff.json`
- Flips five-seed confirmation:
  `reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/five_seed_confirmation.json`

The preparation validator intentionally exposes only `--stage validate`; it
has no training stage. All timing and scientific one-shot permissions are
consumed and all six prepared runs are closed. The frozen rules yield `R160
KEEP` and `FLIPS REJECT`. No scientific gate is currently executable. Every
retry, other seed or candidate, split change, external service, and
final-event access remains blocked while Miguel takes the frozen evidence and
open questions to the research advisor.
