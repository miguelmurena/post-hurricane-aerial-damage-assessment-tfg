# Y8-UAV-P06-R256 timing and scientific evaluation

## Decision scope

Miguel authorized on 2026-08-16 exactly one R256 timing epoch on his Mac while
`Y8-UAV-COMBO-M10-R160` continues on a separate Apple M2. This is a scoped
parallel exception. It does not authorize a 30-epoch R256 scientific run, a
timing repeat, another seed, another candidate, or access to Hurricane Laura.

## Controlled question

R256 isolates input resolution. The control is `Y8-UAV-B00` at 96 px. Both use
the original released building polygon, zero context margin, the same 3,242
building identities, the same 2,270 TRAIN / 972 VALIDATION roles, the same
weights, CPU settings, alpha policy and zero augmentation. The only intended
experimental change is the padded square canvas from 96 px to 256 px.

Dataset-specific hypothesis: the larger canvas may preserve real roof and
facade texture that is lost at 96 px and improve damage classification. Main
risk: 256 px may only add interpolation and computation, because some small
native crops are upsampled and therefore gain no new information.

## Why the timing epoch is required

Existing cost records disagree. The phase-10 timing projected 110.46 minutes
for 30 epochs. A corrected R160-based projection gives 233.78 minutes, while
the phase-11 registry projects 244.62 minutes. The last two values straddle the
registered hard stop of 240 minutes. A fresh one-epoch measurement on the
current Mac is therefore used only to resolve feasibility.

The trainer prints quality metrics automatically, but those values are
prohibited for extraction, comparison, interpretation, or model selection.
Only the elapsed time is retained. If the projection is at most 240 minutes,
the runner stops and requires separate owner authorization before scientific
training. If it is greater than 240 minutes, the current policy imposes a hard
stop.

## Frozen materialized evidence

- Dataset ID: `Y8-UAV-DATASET-R256-v1`.
- Dataset fingerprint: `942fa0f60ef15cdc65997519c49a7d00e16dfc475ea00b0017d87f0866fdaad9`.
- Materialized manifest: `d5233f38f76b4c4b75b0c24d4d56e8b73c07e3f33de1bad9eef4adc29df6d9c6`.
- Effective assignment: `4cfd281a29b63c79a8ba36254f20557c78e51580c4084f9337b21b2c689080ed`.
- Population: 3,242 total, 2,270 TRAIN and 972 VALIDATION across five sources.
- All stored materialization checks pass, including zero augmentation, zero
  cross-role group leakage, rejected preprocessing absent, and zero
  final-event references or reads.

## Execution gates

First run `--stage validate`. It reads and verifies the frozen artifacts,
environment, hashes, geometry and split without loading model weights or
starting an epoch. Only after a `PASS` may `--stage timing` be run exactly
once. The timing runner refuses to overwrite an existing attempt and emits a
failure handoff that explicitly prohibits an automatic retry.

No scientific conclusion and no `KEEP` can result from this timing epoch.

## Timing result

The authorized seed-17 timing epoch completed on 2026-08-16. The measured
epoch, including validation and checkpoint writing, took 385.469 seconds; the
observed total process wall time was 459.004 seconds. The resulting 30-epoch
projection is 192.7345 minutes (about 3 hours 13 minutes), inside the
registered 60-to-240-minute approval band and below the hard stop.

All safety checks pass: one epoch, one epoch checkpoint, the same 3,242
population and roles, seed 17, initial weights, 256 px resolution, zero margin,
zero augmentation, zero Laura references/reads, and no contact with the
parallel M10-R160 job. Model-quality metrics were not extracted or interpreted.

The timing authorization is consumed. The frozen phase-11 ladder starts with
one 30-epoch seed-17 scientific run. Because every run in the 60-to-240-minute
band requires its own approval, seed 17 now needs separate authorization;
seeds 29 and 43 remain unauthorized until the seed-17 evidence is reviewed.

## Seed-17 scientific authorization

Miguel authorized on 2026-08-16 exactly one 30-epoch R256 scientific run with
seed 17 and the measured projection of 192.7345 minutes. Seeds 29 and 43, any
repeat, any other candidate and Hurricane Laura access remain unauthorized.

The scientific preflight checks the timing-report SHA-256, the complete
3,242-row R256 population, 2,270/972 roles, 256 px canvas, zero context margin,
original-polygon geometry, zero augmentation, frozen weights and environment,
seed 17, 30 epochs, CPU/AMP-off settings and the final-event seal without
loading the model or starting an epoch.

The registered primary comparison is R256 versus B00-96. A secondary R256
versus R160 comparison measures whether the step from 160 px to 256 px adds
incremental value. Both are single-variable resolution comparisons. The run
will evaluate all 30 epoch checkpoints over the frozen confidence grid and
report pooled, equal-source, event, class, severe-safety and segmentation
evidence. One seed cannot produce `KEEP`.

The runner consumes the scientific authorization before opening training and
refuses an existing or partial scientific output. On failure, it emits a
non-retry handoff. After completion, seeds 29/43 and every later candidate stay
blocked until Miguel reviews and closes the seed-17 result.

The local scientific preflight passed with 3,242 samples, 2,270 TRAIN, 972
VALIDATION, 256 px, zero margin, seed 17, zero epochs, model not loaded, zero
Laura references/reads and no contact with M10-R160. The only remaining
authorized action is one `--stage all` execution.

## Seed-17 scientific result

The authorized run completed on 2026-08-17: 30 epochs, 30 checkpoints and all
570 checkpoint/threshold evaluations. Epoch 14 and confidence 0.50 were
selected by the registered rule. Training wall time was 91.42 minutes. Every
scientific check passes; Laura remained sealed and M10-R160 was untouched.

Against the registered B00-96 control, R256 is `NEEDS FULL DATA — STRONG
IMPROVEMENT`: equal-source macro F1 improves +0.03810, above the frozen
+0.01943 boundary, all 5/5 sources improve, pooled macro F1 improves +0.01635,
major recall +0.02174, destroyed recall +0.07778 and dangerous false negatives
fall by 9. This is not `KEEP` because it is one seed.

Against the active R160 base, the result is mixed. Equal-source macro F1 falls
-0.01316 and only 1/5 sources improves; Ft Myers falls -0.09805. Pooled macro
F1 is effectively tied (+0.00020). R256 improves combined severe recall
+0.08772 and reduces dangerous false negatives by 20, but minor-damage recall
falls -0.13495, building coverage -0.02160, Dice -0.02409 and foreground mIoU
-0.02583. Thus 256 px trades source-balanced/minor/coverage/segmentation
performance for better severe-damage safety in seed 17.

Scientific recommendation: do not select R256 or close it as the winner from
one seed. Paired seeds 29 and 43 are justified only to test whether the severe
benefit is stable and whether the primary-metric loss versus R160 persists.
They remain unauthorized and each lies in the registered approval band. If
Miguel does not wish to spend that budget, close R256 as inconclusive and
retain the better-supported R160 provisional base.

## Paired seeds 29 and 43 authorization

Miguel authorized on 2026-08-17 two separate 30-epoch executions: seed 29 and
seed 43, at 192.7345 projected minutes each and 385.469 minutes total. The
required order is 29 then 43. Repetitions, finalist seeds 59/71, other
candidates and Laura access remain unauthorized. Three seeds still cannot
produce `KEEP`.

The later-seed runner uses the same R256 dataset, weights, geometry, zero
margin, zero augmentation and evaluation grid. Each seed is compared against
the paired B00 and R160 run with the same seed. Seed 43 is fail-closed until
seed 29 completes with `PASS`. After seed 43, the runner writes the frozen
three-seed aggregate, paired win/loss counts, mean source/class/severe and
segmentation deltas, and the comparison against both controls.

Seed 29 preflight passes with 3,242 samples, 2,270/972 roles, zero epochs,
model not loaded, zero Laura/M10-R160 contact and no existing seed-29 output.
The seed-43 code and paired-control schema pass unit checks, but its execution
preflight correctly remains blocked until seed 29 completes.

## Seed-29 scientific result

Seed 29 completed with `PASS`: 30 epochs, 30 checkpoints and all 570 frozen
checkpoint/threshold evaluations. The registered rule selected epoch 27 and
confidence 0.60. Training wall time was 149.81 minutes. All scientific checks
passed, Hurricane Laura remained sealed, and the separate M10-R160 job was not
touched.

Against B00-96, equal-source macro F1 improved +0.06735, pooled macro F1
+0.05476, combined severe recall +0.05263 and building coverage +0.02469;
dangerous false negatives fell by 12. The result is `NEEDS FULL DATA — STRONG
IMPROVEMENT`, never `KEEP`.

Against R160, equal-source macro F1 improved +0.01945 and pooled macro F1
+0.03035, but combined severe recall fell -0.01754 and dangerous false
negatives increased by 4. The resolution step therefore improved aggregate
performance in seed 29 but did not reproduce the seed-17 severe-safety gain.
Seed 43 remained necessary to evaluate stability.

## Seed-43 and three-seed result

Seed 43 completed with `PASS`: 30 epochs, 30 checkpoints and all 570 frozen
evaluations. The registered rule selected epoch 23 and confidence 0.65.
Training wall time was 177.09 minutes and fresh checkpoint-grid evaluation took
30.65 minutes. Every scientific check passed; Laura had zero references and
zero source reads, and M10-R160 was not touched.

Against B00-96 in seed 43, equal-source macro F1 improved +0.05234 and pooled
macro F1 +0.04483. Destroyed recall improved +0.12222, but major recall fell
-0.06522 and dangerous false negatives increased by 4. Because the major
recall loss exceeded the frozen 0.05 guardrail, the single-seed label is
`NEEDS FULL DATA — INCONCLUSIVE` despite the aggregate gains.

The preregistered aggregate across seeds 17, 29 and 43 passes all strong-
improvement checks against B00. Mean equal-source macro F1 improves +0.05260,
all five sources improve on average, and R256 wins all 3/3 paired seeds.
Pooled macro F1 improves +0.03865, combined severe recall +0.02485, destroyed
recall +0.09259, building coverage +0.01406, Dice +0.01657 and foreground mIoU
+0.01852; major recall is effectively unchanged (-0.00242) and dangerous false
negatives fall by 5.67 on average. The formal decision is `NEEDS FULL DATA —
STRONG IMPROVEMENT ELIGIBLE FOR FIVE-SEED CONFIRMATION`. Three seeds still
cannot produce `KEEP`.

The incremental comparison to the active R160 base is much smaller and less
uniform. Mean equal-source macro F1 improves only +0.00600, with 2 paired wins
and 1 loss and only 3/5 sources improving on average. Pooled macro F1 improves
+0.01437, combined severe recall +0.02047 and dangerous false negatives fall
by 4.67 on average, but building coverage falls -0.00720, minor recall
-0.03114, Dice -0.00789 and foreground mIoU -0.00838. The dangerous-FN effect
is also seed-sensitive: -20, +4 and +2 versus R160 for seeds 17, 29 and 43.

R256 is therefore eligible for a future five-seed phase-12 confirmation but
is not yet a safe replacement for R160. Seeds 59/71, any repeat, another
candidate and final-event access remain unauthorized.

## Owner closure of the P06 resolution decision — 2026-08-17

Miguel reviewed the three-seed trade-off and closed the resolution-only P06
decision. The selected configuration for the current YOLO pipeline is
`Y8-UAV-R160`: 160 px, original released polygon, zero context margin, aspect
ratio preserved, symmetric black padding, bilinear RGB, nearest-neighbour
validity and zero augmentation.

R160 replaces B00-96 provisionally because its mean equal-source macro F1
delta is +0.04659, above the frozen +0.01943 strong-improvement boundary. It
wins all 3/3 paired seeds, is nonnegative in all five sources, keeps the mean
major-recall change within the 0.05 guardrail (-0.01932), improves destroyed
recall +0.04815 and reduces dangerous false negatives by 1.0 on average.

R256 keeps its formal evidence label, `NEEDS FULL DATA — STRONG IMPROVEMENT
ELIGIBLE FOR FIVE-SEED CONFIRMATION`, against B00-96. It is not rejected as an
unpromising treatment, but it is not selected for the current pipeline. Its
increment over R160 is too small and mixed to justify the additional
resolution and cost: +0.00600 equal-source macro F1, 2/3 wins, 3/5 positive
sources, unstable dangerous-false-negative deltas, and lower building
coverage, minor recall, Dice and foreground mean IoU.

The operational decision is therefore `CLOSED BY OWNER — SELECT R160 AS THE
PROVISIONAL P06 RESOLUTION; DO NOT SELECT R256`. This is not a final `KEEP`:
R160 would still require paired seeds 59/71 in phase 12 before the pipeline
can be frozen. Those seeds are not authorized by this closure.

R384, R512 and R768 remain blocked by the registered cost gate. The R1024
content audit and the conditional area-interpolation and square-stretch rows
were not run and are deferred by this owner closure, so a literal full YOLO
repetition of every historical P06 row cannot be claimed. Hurricane Laura
remains sealed with zero references and zero source reads.

The separately authorized `Y8-UAV-COMBO-M10-R160` job remains outside this
resolution-only closure and was not touched. Its eventual result requires its
own review and does not retroactively change the controlled R160-versus-R256
conclusion.
