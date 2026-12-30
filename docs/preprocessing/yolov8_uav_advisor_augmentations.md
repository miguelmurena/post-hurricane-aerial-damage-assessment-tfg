# YOLOv8 UAV advisor-requested augmentation preparation and controlled execution

## Current result

**Preparation ID:** `Y8-UAV-ADVISOR-AUGMENTATIONS-PREPARATION-v1`  
**Control:** provisional zero-margin `Y8-UAV-R160`  
**Status:** `PASS — GAUSSIAN OPERATIONAL REJECT; R160 TIMING COMPLETE; SIX-RUN CONFIRMATION NOT AUTHORIZED`  
**Executed:** one metric-blind R160 seed-59 timing epoch for confirmation planning; one metric-blind timing epoch and one 30-epoch scientific run (seed 17) for `Y8-UAV-A07-GAUSSIAN-R160`; one metric-blind timing epoch and three 30-epoch scientific runs (seeds 17, 29, and 43) for `Y8-UAV-A01-ROT3-R160`; one metric-blind timing epoch and three 30-epoch scientific runs (seeds 17, 29, and 43) for `Y8-UAV-A01-FLIPS-HV-R160`.

On 2026-08-24 Miguel reviewed the completed ROT3 screen by choosing to move
to Gaussian noise. ROT3 remains `NEEDS FULL DATA — INCONCLUSIVE`, receives no
five-seed confirmation, does not enter the pipeline, and is preserved as
completed evidence. `Y8-UAV-A07-GAUSSIAN-R160` then became the only active logical
candidate. Miguel separately authorized exactly one metric-blind CPU timing
epoch, seed 17, on the frozen 3,242-building population. It completed `PASS`:
96.822 seconds including validation/checkpoint writing, 114.246338 seconds
total wall time, and a 48.411-minute projection for 30 epochs
(`WITHIN_TARGET`). The runner extracted or interpreted no quality metrics;
Laura remained at zero references and zero source reads. The timing permission
is consumed. Miguel then separately authorized exactly one 30-epoch Gaussian
scientific run, seed 17, CPU, R160, and batch 16. It completed 30/30 epochs and
checkpoints plus all 570 checkpoint-threshold evaluations; epoch 27 and
confidence 0.65 were selected by the registered rule. The formal result is
`NEEDS FULL DATA — LARGE DETERIORATION`: equal-source macro F1 changed
−0.02336, beyond the −0.01943 deterioration boundary, with declines in 4/5
sources. Pooled macro/weighted F1 and balanced accuracy improved slightly
(+0.00797/+0.01087/+0.01147). Major recall improved +0.01449, destroyed recall
declined −0.01111, and dangerous false negatives changed 88 → 87, so the severe
guardrail passed. Coverage, Dice, and foreground mean IoU also improved
+0.00617/+0.00724/+0.00792. This mixed counterevidence prevents an automatic
`REJECT`, but one seed cannot `KEEP`; R160 remains unchanged pending Miguel's
review. Authorization is consumed and Laura remained 0/0.

On 2026-08-30 Miguel closed Gaussian noise as an operational `REJECT` while
preserving the formal one-seed scientific label `NEEDS FULL DATA — LARGE
DETERIORATION`. R160 remains unchanged, and no later Gaussian seed is
authorized. Miguel also authorized preparation, without training, of the
paired five-seed confirmation for R160 and horizontal/vertical flips. The
prepared block contains six future runs: `B00`, `R160`, and `R160+flips` for
seed 59, followed by the same three conditions for seed 71. Its validation-only
preflight passed all 3,242 frozen cases per run with zero model loads, zero
epochs, zero candidate metrics, and zero Laura references or source reads.
Execution remains locked pending separate authorization of that exact six-run
sequence.

Miguel then authorized exactly one temporary metric-blind R160 timing epoch
with seed 59. It completed `PASS`: 95.854 seconds including validation and
checkpoint writing, 127.493 seconds total wall time, and a 47.927-minute
projection for one 30-epoch R160 run. Combining this fresh R160 projection
with the registered historical B00 and flips training means gives 304.43
training-only minutes for the six-run block; complete checkpoint evaluation
will add wall time. No quality metric was extracted or interpreted, the timing
checkpoint is isolated from future science, and Laura remained 0/0. The
one-shot timing permission is consumed.

On 2026-08-23 Miguel chose to continue with the small-rotation experiment.
The flips result remains `NEEDS FULL DATA — STRONG IMPROVEMENT ELIGIBLE FOR
FIVE-SEED CONFIRMATION`, but is deferred without `KEEP`, `REJECT`, or pipeline
effect. `Y8-UAV-A01-ROT3-R160` then became the only active logical candidate. Its
single authorized metric-blind timing epoch completed `PASS`. It measured
97.7429 seconds including validation and checkpoint writing and projects
48.87145 minutes for 30 epochs. Miguel then separately authorized exactly one
30-epoch ROT3 scientific run with seed 17. It completed all 30 epochs and all
570 registered checkpoint-threshold evaluations. Its source-balanced primary
metric fell by 0.01782, while pooled classification, severe-class recall, and
segmentation improved. The formal one-seed decision is therefore `NEEDS FULL
DATA — INCONCLUSIVE`; ROT3 is not `KEEP` and does not change the pipeline.

On 2026-08-24 Miguel authorized exactly two additional paired ROT3 runs:
seeds 29 and 43, in that order, under the same CPU/R160/batch-16/30-epoch
protocol and the same 2,270 TRAIN / 972 VALIDATION roles. Both completed all
30 epochs/checkpoints and 570 evaluations. Seed 29 returned `NEEDS FULL DATA —
SEVERE-CLASS SAFEGUARD FAILED`; seed 43 returned `NEEDS FULL DATA —
INCONCLUSIVE`. The seed-43 training and evaluation succeeded, but the first
three-seed aggregation raised `KeyError: 'delta'` because recall shortcuts use
`drop` and the dangerous-FN shortcut contains candidate/control counts. The
recovery recomputed deltas from the complete stored metrics, loaded no model,
started zero epochs, and retained the original failure artifact.

The recovered three-seed screen is `NEEDS FULL DATA — INCONCLUSIVE`.
Equal-source macro F1 changes by −0.00070 on the mean, with 2/3 paired wins but
only 1/5 mean-positive sources. Major recall changes +0.01932 and destroyed
recall −0.00741, both within the registered safety bound, while dangerous
false negatives worsen by 1.67. Pooled macro F1 improves +0.01117, but balanced
accuracy changes −0.00200. Coverage, Dice, foreground mean IoU, and missed-
building rate deteriorate by −0.02160, −0.02138, −0.02131, and +0.02160;
mask mAP50-95 improves only +0.00369. Three seeds cannot produce `KEEP`.

Miguel approved the common visual sheet on 2026-08-21. That approval closes
only the visual gate; it does not authorize timing, training, external search,
another candidate, or final-event access.

On 2026-08-22 Miguel explicitly rejected rebuilding the split and retained the
exact frozen 2,270 TRAIN / 972 VALIDATION assignment used by the previous
YOLO/R160 experiments. This preserves paired comparability with the existing
R160 control. It also fixes the interpretation boundary: results are
within-source comparisons across five known orthomosaics and cannot establish
transfer to an unseen orthomosaic, region, or disaster event.

Miguel authorized preparation of exactly the three candidates requested by the
advisor: complete horizontal/vertical flips, one small geometry-safe rotation,
and one mild Gaussian-noise level selected using only TRAIN images. No external
search, download, dependency installation, external service, candidate model
metric, or Hurricane Laura access was authorized or used.

Preparation does not add any candidate to the pipeline. The historical
`UAV-A01 — REJECT` result remains valid for the earlier scratch-CNN screen and
for the earlier in-place continuous rotations that clipped building evidence.
The flips row now has three controlled YOLO/R160 seeds and is formally `NEEDS
FULL DATA — STRONG IMPROVEMENT ELIGIBLE FOR FIVE-SEED CONFIRMATION`; the
rotation row is now `NEEDS FULL DATA — INCONCLUSIVE`, while Gaussian is
`NEEDS FULL DATA — LARGE DETERIORATION`. No candidate has been added to the
pipeline.

## Frozen candidates

| Logical candidate | Frozen definition | Scope | Current decision |
|---|---|---|---|
| `Y8-UAV-A01-FLIPS-HV-R160` | Independent exact horizontal and vertical flips, each with probability 0.5; four possible states: identity, H, V, H+V | TRAIN only | `NEEDS FULL DATA — STRONG IMPROVEMENT ELIGIBLE FOR FIVE-SEED CONFIRMATION` (seeds 17/29/43; not `KEEP`) |
| `Y8-UAV-A01-ROT3-R160` | Probability 0.5; angle uniformly sampled from −3° to +3° when applied; rotate image, alpha validity, and polygon together; fit the complete 160 px source canvas inside the output | TRAIN only | `NEEDS FULL DATA — INCONCLUSIVE` (seeds 17/29/43 complete; not `KEEP`; no pipeline effect) |
| `Y8-UAV-A07-GAUSSIAN-R160` | Probability 0.5; independent zero-mean Gaussian RGB noise with one frozen level, σ=2 on the 0–255 scale; alpha-invalid RGB remains black | TRAIN only | Formal: `NEEDS FULL DATA — LARGE DETERIORATION` (seed 17; 4/5 sources decline; severe guardrail passes). Operational: `REJECT`; R160 retained and no later Gaussian seed authorized. |

Random parameters are derived from the transform protocol, logical candidate,
seed, epoch, and sample ID. They are independent of data-loader order.
VALIDATION is bit-exact to the unaugmented R160 control for all three profiles.

## Dataset-specific hypotheses

### Complete flips

Overhead damage labels should be reflection-invariant, while flight direction,
street layout, and source orientation may act as shortcuts. Exact flips test
orientation robustness without interpolation, new fill, target clipping, or
building-detail loss. The earlier H/V screen did not improve the scratch CNN;
this new row asks the narrower advisor-requested YOLO/R160 question and does
not erase the prior result.

### Small geometry-safe rotation

The earlier ±15° and ±40° definitions failed because they rotated a zero-margin
crop in place and clipped the building. The new candidate uses only ±3° and a
fit-inside scale. At the maximum angle the linear scale is 0.951506 and the
polygon-area ratio is approximately 0.90536. This preserves the complete
visible building but slightly reduces its rendered scale; any future model
comparison must interpret the candidate as small rotation plus the minimum
shrink required to avoid clipping.

The ±3° bound was fixed without a parameter sweep: it is the largest simple
whole-degree bound under the preregistered requirement that at least 95% of
the linear scale remain when the full square canvas is fitted inside itself.

### Mild Gaussian noise

Source-specific sensor and resampling texture may become a shortcut. A single
mild noise level may reduce that sensitivity without hiding roof breaks,
debris, or minority-class evidence. The treatment is augmentation, not
denoising, and does not reintroduce the rejected median 3×3 filter.

The level was selected from all 2,270 TRAIN images only. For each image, the
audit used alpha-valid building pixels whose 3×3 neighborhood remained inside
the building, retained the smoothest 25%, and estimated high-frequency RGB
variation using a MAD-corrected four-neighbor residual. The TRAIN distribution
was:

| Statistic | Robust σ on 0–255 scale |
|---|---:|
| Minimum | 0.00000 |
| 25th percentile | 0.66304 |
| Median | 0.66304 |
| 75th percentile | 1.32608 |
| Maximum | 7.29343 |

The single frozen level is the ceiling of the TRAIN 75th percentile, bounded
to the mild safety interval [1, 8]: **σ=2**, or 0.007843 after division by 255.
No VALIDATION or final-event image was read for this choice. At deterministic
epoch 0, 49.0% of TRAIN samples receive noise; within applied samples, 99.09%
of alpha-valid pixels change in at least one RGB channel and the measured RGB
RMSE is 2.01537 uint8 levels.

## Geometry, minority-class, alpha, and loader gates

The no-training audit used all 2,270 TRAIN buildings, including 322
`major damage` and 207 `destroyed` cases.

| Check | Result |
|---|---:|
| H/V transformed polygons clipped | 0 |
| Polygons clipped at −3° or +3° | 0 |
| Minimum rotation linear scale | 0.951506 |
| Minimum rotation polygon-area ratio | 0.905363 |
| Rotated severe-class polygons clipped | 0 |
| Nonblack RGB values in alpha-invalid pixels | 0 |
| VALIDATION samples augmented | 0 |

The real Ultralytics loader accepted all three profiles. Geometric candidates
kept RGB, alpha validity, boxes, and masks aligned. Gaussian noise changed
TRAIN RGB while leaving validity, boxes, and masks bit-exact. For every
profile, the inspected VALIDATION tensor was bit-exact to the unaugmented R160
control.

## Visual evidence

One local-only contact sheet uses the same 20 deterministic TRAIN buildings:
one per available source/class cell plus one additional `destroyed` building.
It shows control, exact horizontal flip, exact vertical flip, the worst-case
+3° safe rotation, and σ=2 Gaussian noise. Technical inspection found no
building clipping, polygon misalignment, invalid-pixel leakage, or unexplained
artifact. The Gaussian effect is intentionally subtle. Miguel approved the
sheet on 2026-08-21.

The image is local and ignored:

```text
outputs/local_context/yolov8_uav_advisor_augmentations/advisor_augmentation_visual.png
```

It must not be staged, committed, pushed, or published.

## Authorized flips timing result — 2026-08-22

Miguel separately authorized exactly one temporary CPU timing epoch for
`Y8-UAV-A01-FLIPS-HV-R160`: seed 17, R160, batch 16, and the unchanged frozen
2,270 TRAIN / 972 VALIDATION roles. The authorization excluded a repeat, a
scientific run, another seed, the rotation and Gaussian candidates, external
access, and Hurricane Laura.

The preflight passed all 3,242 inputs before the model was loaded. The single
epoch then completed with one registered epoch checkpoint:

| Timing-only result | Value |
|---|---:|
| Epoch time including validation and checkpoint | 98.878 s |
| Total observed wall time | 115.830 s |
| Linear projection for 30 epochs | 49.439 min |
| Registered time band | `WITHIN_TARGET` |

Ultralytics displayed its normal quality statistics in the console, but the
timing runner did not extract, interpret, compare, or use them. Therefore this
result says only that the candidate works end to end and gives a cost estimate;
it provides no evidence that flips improve the model. The one-shot timing
authorization is consumed and cannot be reused.

## Scientific seed-17 authorization and preflight — 2026-08-22

After reviewing the timing result, Miguel requested the terminal command for
the complete flips experiment. This separately authorizes exactly one
scientific run: 30 epochs, seed 17, CPU, R160, batch 16, the unchanged 2,270
TRAIN / 972 VALIDATION roles, and the registered evaluation of all 30
checkpoints across 19 confidence thresholds (570 checkpoint-threshold pairs)
against the frozen R160 seed-17 control.

The fail-closed preflight passed all 3,242 inputs with zero model loads and zero
new epochs. It reverified the dataset, timing evidence, initial weights,
profile, R160 control, decision gates, environment, and Laura seal. Scientific
metrics are authorized for this run. A single seed cannot produce `KEEP`.

The authorization excludes any retry after failure, later seed, rotation,
Gaussian noise, combined treatment, split rebuild, external access, or final
event access. The one-shot authorization is consumed immediately before the
model is loaded. Training is projected at 49.439 minutes; full wall time will
be longer because the 30-checkpoint evaluation follows training.

## Scientific flips result — seed 17 — 2026-08-22

The authorized run completed successfully: 30 epochs, 30 epoch checkpoints,
and all 570 registered checkpoint-threshold evaluations. The frozen rule
selected epoch 28 (file `epoch27.pt`) at confidence 0.60. Training wall time
was 46.997 minutes. All scientific checks passed, and Hurricane Laura remained
sealed with zero references and zero source reads.

Against the paired R160 seed-17 control, equal-source macro F1 changed by only
+0.00349, inside the frozen ±0.01943 variability band. The pooled metrics were
more favorable: macro F1 +0.02982, weighted F1 +0.02200, and balanced accuracy
+0.02627. Four of five sources improved, but Ft Myers Beach fell by 0.08568;
therefore the source-balanced result is not stable enough to select the
candidate from one seed.

The minority and severe-class signal is favorable. F1 increased for all four
classes. `Major damage` precision/recall/F1 changed by +0.02254/+0.10870/
+0.07739, and `destroyed` by +0.01940/+0.01111/+0.01537. Dangerous false
negatives decreased from 88 to 73, so the severe-class guardrail passed.

The segmentation evidence is mixed. Mask mAP50-95 improved by +0.02956, but
building coverage fell by 0.01646, missed-building rate rose by 0.01646,
Dice fell by 0.01444, and foreground mean IoU fell by 0.01279. In counts, the
model missed 43 validation buildings versus 27 for R160. These losses prevent
treating the favorable pooled classification result as a sufficient one-seed
win.

The formal decision is `NEEDS FULL DATA — INCONCLUSIVE`; one seed cannot
produce `KEEP`, and the pipeline remains R160 without flips. Paired seeds 29
and 43 would be the useful next experiment if Miguel chooses to resolve this
candidate, because they test whether the severe-class gains and the Ft Myers/
coverage losses repeat. They are not authorized by the completed seed-17 run.

## Scientific flips seed-29 authorization and preflight — 2026-08-22

After reviewing seed 17, Miguel authorized exactly one paired follow-up: seed
29, 30 CPU epochs, R160, batch 16, the unchanged 2,270 TRAIN / 972 VALIDATION
roles, and all 30-checkpoint/570 checkpoint-threshold evaluations against the
frozen R160 seed-29 control. Seed 43, retry, rotation, Gaussian noise, another
candidate, split changes, external access, and Hurricane Laura remain outside
this authorization.

The runner now accepts only the registered paired seed ladder at the transform
layer while the one-shot configuration gate restricts this execution to seed
29. This changes only the deterministic model/augmentation seed; probabilities,
geometry, data, control, training schedule, and evaluation rule are unchanged.

The full preflight passed all 3,242 inputs: 2,270 TRAIN and 972 VALIDATION,
seed-17 evidence and the paired R160 seed-29 control matched their registered
hashes, and the new output/report locations were empty. No model was loaded,
no epoch started, and Laura remained at zero references and zero source reads.

## Scientific flips result — seed 29 and interim seeds 17/29 — 2026-08-23

The one-shot seed-29 run completed successfully: 30 epochs, 30 checkpoints,
and 570 evaluations. The registered rule selected epoch 24 (file `epoch23.pt`)
at confidence 0.45. All checks passed, report hashes match, and Hurricane Laura
remained sealed with zero references and zero source reads.

Against paired R160 seed 29, equal-source macro F1 improved by +0.04243, above
the +0.01943 boundary, so this isolated seed is `NEEDS FULL DATA — STRONG
IMPROVEMENT`. Pooled macro F1, weighted F1, and balanced accuracy changed by
+0.00485, +0.00706, and +0.03293. Major recall improved +0.05072, destroyed
recall +0.02222, and dangerous false negatives decreased from 74 to 64.
Coverage, Dice, foreground mean IoU, and mask mAP50-95 all improved.

The result is not uniformly favorable. Only three of five sources improved:
Kennedy changed -0.01066 and the Ida source -0.04580, while Idalia changed
+0.21894. Destroyed recall rose, but destroyed precision and F1 fell by
-0.08373 and -0.03757. This prevents treating seed 29 alone as sufficient.

Across paired seeds 17/29, both seeds win on the primary metric and the mean
equal-source macro F1 delta is +0.02296, just above the registered boundary.
Major recall improves +0.07971 and dangerous false negatives decrease by 12.5
on average. Mean segmentation is approximately neutral except for mask
mAP50-95 (+0.02101). The principal cautions remain source instability—the
mean gain is concentrated in Idalia—and mean destroyed precision/F1 changes
of -0.03217/-0.01110 despite recall +0.01667.

The formal interim decision remains `NEEDS FULL DATA — INCONCLUSIVE`: only two
of the planned seeds 17/29/43 are complete, so the three-seed rule cannot yet
be applied and `KEEP` is prohibited. The scientifically useful next step is
seed 43.

## Scientific flips seed-43 authorization and preflight — 2026-08-23

After reviewing the two-seed interim result, Miguel authorized exactly the
final paired screen run: seed 43, 30 CPU epochs, R160, batch 16, the unchanged
2,270 TRAIN / 972 VALIDATION roles, and all 30-checkpoint/570
checkpoint-threshold evaluations against the frozen R160 seed-43 control.
This authorization changes only the deterministic model/augmentation seed.

The fail-closed preflight passed all 3,242 inputs and verified by hash the
completed seed-17 and seed-29 evidence, the two-seed interim report, and the
paired R160 seed-43 control. Output locations are empty. No model was loaded,
no epoch started, and Hurricane Laura remained at zero references and zero
source reads.

The authorization is one-shot and excludes retry, seeds 59/71, rotation,
Gaussian noise, another candidate, split changes, external access, and final
event access. It does not produce `KEEP` or change the pipeline. The next gate
is one manual `--stage all` execution followed by Miguel's review of the
three-seed result.

## Scientific flips result — seed 43 and three-seed screen — 2026-08-23

Seed 43 completed successfully: 30 epochs, 30 checkpoints, and all 570
registered evaluations. The rule selected epoch 27 (file `epoch26.pt`) at
confidence 0.65. The summary and comparison hashes match, all 17 scientific
checks pass, and Hurricane Laura remained at zero references and zero source
reads.

Against paired R160 seed 43, equal-source macro F1 improves by +0.02244,
above the +0.01943 strong boundary. All five sources improve for this seed,
major and destroyed recall change by +0.00725 and +0.02222, and dangerous
false negatives decrease from 76 to 71. The isolated decision is `NEEDS FULL
DATA — STRONG IMPROVEMENT`.

Across seeds 17/29/43, the candidate wins 3/3 paired seeds. The mean
equal-source macro F1 delta is +0.02278, with pooled macro F1 +0.01534,
weighted F1 +0.01149, and balanced accuracy +0.01544. Four of five sources
improve on average. Major precision/recall/F1 change by +0.02934/+0.05556/
+0.04608. Destroyed recall improves +0.01852 and dangerous false negatives
fall by 10.0 on average, but destroyed precision falls by 0.01201 and its F1
is approximately neutral (+0.00112).

The result has two important cautions. First, Idalia contributes +0.09583 to
the mean source delta; excluding it, the other four sources average only
+0.00452, and Ft Myers remains slightly negative at -0.00974. Second, mask
mAP50-95 improves +0.02278, but building coverage falls -0.02126, missed-
building rate rises +0.02126, Dice falls -0.02020, and foreground mean IoU
falls -0.01934. Seed 43 is the least stable segmentation run: coverage falls
6.79 points and missed buildings rise from 20 to 86.

The frozen advancement checks pass, so the formal three-seed decision is
`NEEDS FULL DATA — STRONG IMPROVEMENT ELIGIBLE FOR FIVE-SEED CONFIRMATION`.
This is not `KEEP`: seeds 59/71, a paired uncertainty interval, and evidence
that the gain is not driven by one source are still missing. No later seed,
retry, rotation, Gaussian candidate, pipeline change, or final-event access is
authorized. R160 without flips remains the provisional pipeline pending
Miguel's review.

## R160 and flips seed-59/71 confirmation preparation — 2026-08-30

Miguel authorized preparation only, explicitly without training, for the two
missing seeds in the five-seed confirmation. Each seed requires three paired
conditions on the unchanged split: `B00` establishes whether R160 itself is
confirmed, `R160` is the same-seed reference for flips, and `R160+flips` tests
the candidate. The frozen order is seed 59 `B00 → R160 → R160+flips`, then seed
71 in the same order. This is six future runs, not four, because reusing only
the existing seed-17 B00 result would not provide a paired seed-59/71 test of
R160.

The five-seed flips rule remains preregistered: mean paired equal-source macro
F1 improvement at least +0.01; Student-t 95% interval above zero using seeds
17/29/43/59/71; no source mean loss worse than -0.02; no major or destroyed
recall loss worse than -0.05; and a strictly positive mean primary effect after
leaving out any one seed or any one source. R160 is separately confirmed
against B00 using the same five seeds and safety checks. These leave-one-out
checks operationalize the existing requirement that the result not be driven
by one source or one seed.

The validation-only preparer generated six disabled run definitions and
verified the frozen population and role assignments: 3,242 cases, 2,270 TRAIN,
972 VALIDATION, and all future output locations empty. It loaded zero models,
started zero epochs, computed zero candidate metrics, and kept Hurricane Laura
at zero references and zero source reads. Preparation is complete; scientific
execution, timing, retry, split changes, and final-event access remain
unauthorized.

## ROT3 activation, preflight, and timing result — 2026-08-23

Miguel selected `Y8-UAV-A01-ROT3-R160` as the next logical experiment. This
advanced the active candidate but did not reject or confirm flips. Miguel then
separately authorized exactly one metric-blind timing epoch. R160 without
geometric augmentation remains the provisional pipeline.

The timing definition is frozen to one possible CPU epoch with seed 17, R160,
batch 16, and the unchanged 2,270 TRAIN / 972 VALIDATION roles. The candidate
applies a probability-0.5 uniform rotation from -3 to +3 degrees only in
TRAIN. RGB uses bilinear interpolation, validity and masks use nearest
interpolation, the full source canvas is fitted inside the output, and
VALIDATION remains unaugmented. Ultralytics' other augmentations remain zero.

The zero-epoch preflight passed all 3,242 cases. It reverified the prepared
profile, visual approval, static and real-loader evidence, dataset and split
fingerprints, environment, initial-control compatibility, and final-event
seal. The reused full-TRAIN gate still contains zero clipped rotation
polygons, including the severe classes, with minimum linear scale 0.951506.
No model was loaded, no epoch or candidate metric was produced, no split was
rebuilt, and Hurricane Laura remained at zero references and zero source
reads.

The one authorized timing epoch completed `PASS` on CPU with seed 17. The
measured epoch time, including validation and checkpoint writing, was 97.7429
seconds; observed total wall time was 114.6065 seconds. Linear projection to
30 epochs is 48.87145 minutes, which is `WITHIN_TARGET` under the preregistered
60-minute target. Exactly one timing epoch/checkpoint was produced. The runner
did not extract, interpret, compare, or use model-quality metrics, although
the underlying trainer automatically printed them to its console. No
scientific training, retry, other seed, other candidate, split remap, or final
event access occurred; Hurricane Laura remained at zero references and zero
source reads.

The timing authorization is consumed.

## ROT3 seed-17 scientific authorization and zero-epoch preflight — 2026-08-23

After reviewing the timing projection, Miguel explicitly authorized exactly
one complete 30-epoch ROT3 scientific run: CPU, R160, batch 16, seed 17, the
unchanged 2,270 TRAIN / 972 VALIDATION roles, and the frozen fit-inside
rotation profile. The run will evaluate all 30 checkpoints and the registered
570 checkpoint-threshold pairs against the frozen R160 seed-17 control.
Scientific metrics may be used for this comparison. One seed cannot produce
`KEEP`.

The full preflight passed all 3,242 cases without loading the model or starting
an epoch. It reverified timing evidence, dataset and assignment fingerprints,
the R160 seed-17 control, the decision gates, exact ROT3 profile, clean
VALIDATION, the absence of previous ROT3 scientific output, and the final-event
seal. Hurricane Laura remained at zero references and zero source reads.

The one-shot authorization was consumed immediately before model loading. The
authorized run completed; it may not be repeated without separate
authorization. Another seed, Gaussian noise, flips confirmation, another
candidate, split remapping, external access, and final-event access remain
unauthorized.

## ROT3 scientific result — seed 17 — 2026-08-23

The authorized CPU run completed all 30 epochs in 50.58866 minutes and wrote
all 30 epoch checkpoints. The registered evaluation covered all 570
checkpoint-threshold pairs and selected epoch 30 at confidence 0.55. All
scientific checks pass, the 2,270 TRAIN / 972 VALIDATION assignment remains
unchanged, augmentation is restricted to TRAIN, and Hurricane Laura remained
at zero references and zero source reads.

The preregistered primary result is mixed and slightly unfavorable. Equal-
source macro F1 changed from 0.55534 for the R160 seed-17 control to 0.53751
for ROT3, a delta of -0.01782. Two of five sources improved and three declined:
Kennedy Green +0.03464, San Carlos Island -0.00675, Ft Myers Beach -0.09110,
Hurricane Ida +0.01525, and Hurricane Idalia -0.04115. The primary delta is
only 0.00161 above the preregistered large-deterioration boundary of -0.01943,
so the formal decision is `NEEDS FULL DATA — INCONCLUSIVE`, not a large-
deterioration `REJECT` and not an improvement eligible for `KEEP`.

Pooled metrics move in the opposite direction: macro F1 +0.02349, weighted F1
+0.01498, and balanced accuracy +0.04037. These gains do not override the
equal-source primary metric because pooled values give more influence to the
larger sources. Minority-class evidence is encouraging but not uniform:
major-damage recall/F1 improve +0.13768/+0.07786 and destroyed recall/F1
improve +0.02222/+0.00864, while their precision changes by
-0.01187/-0.00370. Dangerous false negatives fall from 88 to 68.

Segmentation also improves in this seed: building coverage +0.01235, missed-
building rate -0.01235, Dice +0.01396, foreground mean IoU +0.01490, and mask
mAP50-95 +0.02065; missed buildings fall from 27 to 15. Brier score and ECE
diagnostics improve, but this is detection-confidence calibration and not
full four-class probability calibration.

Training losses continue to fall while validation segmentation and
classification losses rise after early minima, which is a generalization-gap
caution. Epoch 30 remains the authoritative checkpoint because the frozen
selection rule uses the registered task metrics rather than validation loss.
One seed, development-validation checkpoint/threshold selection, and the
within-known-source split prevent any unseen-source, unseen-region, or unseen-
event claim.

The pipeline effect remains `NONE_RETAIN_R160_WITHOUT_ROT3`. Miguel authorized
exactly paired seeds 29 and 43 on 2026-08-24, in that order. Seed 29 passed its
zero-model preflight; seed 43 remains blocked until seed 29 returns `PASS`.
No repeat, seed 59/71, other candidate, split change, or final-event access is
authorized. The resulting three-seed screen cannot produce `KEEP`.

## Leakage and evaluation boundary

- Parameters were measured only from TRAIN.
- Augmentation is applied after the split and only to TRAIN.
- VALIDATION remains clean and does not select the noise level or rotation.
- Hurricane Laura remains sealed with zero references and zero source reads.
- The frozen phase-11 split places different, group-disjoint buildings from
  the same known orthomosaic in both roles. Miguel explicitly retained this
  existing within-source design on 2026-08-22 and rejected a split rebuild.
- The paired candidate-versus-R160 comparison remains valid inside that frozen
  design, but absolute validation metrics may be optimistic and must not be
  presented as unseen-source or unseen-event generalization.

## Evidence and reproduction

- Definition: `configs/yolov8_uav_advisor_augmentations.json`
- Transforms: `scripts/yolov8_uav_advisor_augmentations.py`
- Static audit: `scripts/audit_yolov8_uav_advisor_augmentations.py`
- Loader audit: `scripts/audit_yolov8_uav_advisor_augmentations_loader.py`
- Sanitized evidence:
  `reports/yolov8_uav/Y8-UAV-ADVISOR-AUGMENTATIONS-v1/`
- Flips timing authorization: `configs/yolov8_uav_advisor_flips_timing.json`
- Fail-closed timing runner: `scripts/run_yolov8_uav_advisor_flips_timing.py`
- Sanitized flips timing result:
  `reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/timing_epoch.json`
- Flips scientific authorization:
  `configs/yolov8_uav_advisor_flips_scientific.json`
- Flips seed-29 scientific authorization:
  `configs/yolov8_uav_advisor_flips_seed29_scientific.json`
- Flips seed-43 scientific authorization:
  `configs/yolov8_uav_advisor_flips_seed43_scientific.json`
- Fail-closed scientific runner:
  `scripts/run_yolov8_uav_advisor_flips_scientific.py`
- Sanitized flips scientific result:
  `reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/summary.json`
- Paired comparison with R160 seed 17:
  `reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/comparison_to_r160_seed17.json`
- Sanitized seed-29 result and paired comparison:
  `reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/seed29/`
- Interim two-seed comparison:
  `reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/two_seed_interim_comparison.json`
- Sanitized seed-43 result and paired comparison:
  `reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/seed43/`
- Three-seed comparison:
  `reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/three_seed_comparison.json`
- ROT3 timing preparation:
  `configs/yolov8_uav_advisor_rot3_timing.json`
- Fail-closed ROT3 timing runner:
  `scripts/run_yolov8_uav_advisor_rot3_timing.py`
- Sanitized ROT3 timing result:
  `reports/yolov8_uav/Y8-UAV-A01-ROT3-R160/timing_epoch.json`
- ROT3 seed-17 scientific authorization:
  `configs/yolov8_uav_advisor_rot3_scientific.json`
- Fail-closed ROT3 scientific runner:
  `scripts/run_yolov8_uav_advisor_rot3_scientific.py`
- Sanitized ROT3 seed-17 scientific result:
  `reports/yolov8_uav/Y8-UAV-A01-ROT3-R160/summary.json`
- Paired ROT3 comparison with R160 seed 17:
  `reports/yolov8_uav/Y8-UAV-A01-ROT3-R160/comparison_to_r160_seed17.json`
- ROT3 paired seed-29/43 authorization:
  `configs/yolov8_uav_advisor_rot3_later_seeds.json`
- Fail-closed ROT3 paired-seed runner:
  `scripts/run_yolov8_uav_advisor_rot3_later_seeds.py`
- Sanitized ROT3 seed-29 and seed-43 results:
  `reports/yolov8_uav/Y8-UAV-A01-ROT3-R160/seed29/` and
  `reports/yolov8_uav/Y8-UAV-A01-ROT3-R160/seed43/`
- ROT3 three-seed comparison:
  `reports/yolov8_uav/Y8-UAV-A01-ROT3-R160/three_seed_comparison.json`
- Gaussian timing preparation:
  `configs/yolov8_uav_advisor_gaussian_timing.json`
- Fail-closed Gaussian timing runner:
  `scripts/run_yolov8_uav_advisor_gaussian_timing.py`
- Sanitized Gaussian timing result:
  `reports/yolov8_uav/Y8-UAV-A07-GAUSSIAN-R160/timing_epoch.json`
- Gaussian seed-17 scientific authorization:
  `configs/yolov8_uav_advisor_gaussian_scientific.json`
- Fail-closed Gaussian scientific runner:
  `scripts/run_yolov8_uav_advisor_gaussian_scientific.py`
- Sanitized Gaussian seed-17 scientific result:
  `reports/yolov8_uav/Y8-UAV-A07-GAUSSIAN-R160/summary.json`
- Paired Gaussian comparison with R160 seed 17:
  `reports/yolov8_uav/Y8-UAV-A07-GAUSSIAN-R160/comparison_to_r160_seed17.json`
- R160/flips five-seed confirmation preparation:
  `configs/yolov8_uav_r160_flips_five_seed_confirmation.json`
- Validation-only confirmation preparer:
  `scripts/prepare_yolov8_uav_r160_flips_five_seed_confirmation.py`
- Confirmation preparation record:
  `docs/preprocessing/yolov8_uav_r160_flips_five_seed_confirmation.md`
- R160 seed-59 timing authorization and runner:
  `configs/yolov8_uav_r160_confirmation_timing.json` and
  `scripts/run_yolov8_uav_r160_confirmation_timing.py`
- Sanitized R160 seed-59 timing result:
  `reports/yolov8_uav/Y8-UAV-R160/timing_seed59_epoch.json`
- Automated checks: `tests/test_yolov8_uav_advisor_augmentations.py`

## Remaining gate

ROT3 remains formally `NEEDS FULL DATA — INCONCLUSIVE` and closed without
later seeds. Gaussian retains the formal one-seed label `NEEDS FULL DATA —
LARGE DETERIORATION`, but Miguel has closed it operationally as `REJECT`:
R160 is retained and no later Gaussian seed is authorized. The flips
three-seed result remains eligible for five-seed confirmation and is not
`KEEP`.

The R160/flips seed-59/71 confirmation is prepared but not authorized to run.
The separate R160 timing permission is complete and consumed. The next exact
gate is Miguel reviewing the estimate and separately authorizing the frozen
six-run order: seed 59 `B00 → R160 → R160+flips`, then seed 71 in the same
order. No scientific epoch, timing repeat, additional candidate, split change,
external access, or final-event access is implied.
