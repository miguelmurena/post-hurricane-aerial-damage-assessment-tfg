# Y8-UAV overnight R160 screen

## Status

All three seed-17 runs passed their execution checks. The [owner review](#owner-decision-after-review)
on 18 August resolved the A06 conflict in favor of the registry rule.
A03 and A06 were excluded. A05 remained inconclusive. The pre-review
recommendations below document what was known at the time.

Miguel authorized on 2026-08-18 one unattended, sequential block of exactly
three independent R160 candidates:

1. `Y8-UAV-A06-BALANCED-R160`;
2. `Y8-UAV-A03-CROP90-R160`;
3. `Y8-UAV-A05-SHADOW10-25-R160`.

Each candidate starts from the same frozen `Y8-UAV-R160` control. Treatments
are not accumulated or combined. The development population remains 2,270
TRAIN and 972 VALIDATION buildings across five known UAS sources. Hurricane
Laura remains sealed and cannot be referenced or read.

## Candidate definitions and hypotheses

### A06 tempered class-source sampling

Only the TRAIN sampler changes. Every sample receives weight
`1/sqrt(class_count * source_count)` and 2,270 items are drawn with replacement
per epoch. The fixed seed is 17. The hypothesis is that tempered exposure to
minority damage classes and sources may improve `major damage` and `destroyed`
learning while reducing dominant-source shortcuts. The main risk is repeated
exposure and overfitting to rare individual buildings. Image pixels and
VALIDATION sampling are unchanged.

### A03 adaptive crop 90

Only TRAIN images receive a deterministic per-sample/per-epoch source-window
displacement. The selected crop must retain at least 90% of the building
evidence visible in the frozen R160 control and is rendered to 160x160. The
hypothesis is reduced dependence on perfect building centring. The main risk
is loss of peripheral debris evidence. All 30-epoch renders are prepared in a
local ignored cache before model training.

### A05 soft shadow 10-25

Only TRAIN images can receive the coherent shadow, with probability 0.5,
10-25% building coverage, transmission 0.70-0.85 and R160-scaled soft-edge
radius. The hypothesis is increased robustness to illumination differences
between UAV flights. The main risk is hiding genuine roof or debris cues.

## Authorized execution

For each candidate, the runner performs one timing epoch and then exactly one
30-epoch scientific run with seed 17. Timing-epoch model-quality metrics are
not extracted or used. Scientific metrics are calculated and compared with
the frozen R160 seed-17 control.

Miguel explicitly overrode the previous 240-minute cost stop for this block.
A timing projection above four hours is recorded but does not stop or skip the
scientific run. The sequence stops only on a technical or scientific-integrity
failure, because continuing after a failed invariant could invalidate the
comparison.

Not authorized:

- candidate repetitions;
- seeds other than 17;
- combinations between treatments;
- any other candidate;
- any Hurricane Laura access;
- a `KEEP` decision from this single seed.

## Pre-run verification

The following checks passed without loading a model or starting an epoch:

- active branch `miguel/uav-preprocessing`;
- frozen R160 dataset hashes and exact TRAIN/VALIDATION populations;
- zero overlap of sample, building and split groups;
- zero Hurricane Laura references or source reads;
- deterministic A06 sampling schedule;
- A03 90% retention and R160 cache path on a representative subset;
- A05 parameter bounds and representative visual sheet;
- real pinned YOLO loader for all three candidates;
- black RGB restoration for alpha-invalid pixels;
- bit-exact unaugmented VALIDATION tensors versus R160.

The executable definition is
`configs/yolov8_uav_overnight_r160.json`. The only authorized runner is
`scripts/run_yolov8_uav_overnight_r160.py`. At successful completion it writes
a concise copy/paste report to
`outputs/local_context/yolov8_uav_overnight_r160/OVERNIGHT_RESULTS_TO_PASTE.txt`.

## Interpretation boundary

The output is within-source validation on five known UAS sources. It is useful
for screening the three candidates, including minority-class and source-level
effects, but it is not unseen-event evidence. A single seed can yield only
`NEEDS FULL DATA` outcomes, never `KEEP`.

## A06 result and reporting recovery

The first overnight attempt completed the full preflight, all 68,100 A03
cache items, A06 timing, 30 scientific epochs, 30 checkpoints and all 570 A06
checkpoint/threshold evaluations. A06 selected epoch 14 at confidence 0.60.
Its 30-epoch timing projection was 61.98 minutes.

The runner then raised `KeyError: metrics_by_source` because it passed the
complete internal evaluation summary to a comparison function expecting the
sanitized summary. The training and evaluation had already completed and both
summary files were valid. Recovery verified all 17 exit checks and exact
agreement between the full and sanitized summaries, then created the missing
comparison with zero model loads, zero epochs and zero repeated inference.

A06 changes equal-source macro F1 by -0.03305 and pooled macro F1 by -0.01365
versus R160. Major-damage recall improves by +0.14493, destroyed recall changes
by -0.03333, and dangerous false negatives fall from 88 to 68. The registered
single-seed result is `NEEDS FULL DATA — LARGE DETERIORATION`; `KEEP` remains
prohibited.

The corrected runner now normalizes fresh summaries correctly, recovers a
completed evaluation without recomputation, and reuses the validated full
preflight and A03 cache after interruption. A03 and A05 have not started their
timing or scientific runs. Hurricane Laura remains at zero references and zero
source reads.

## Completed three-candidate screen

The resumed sequence completed A03 and A05 without another interruption. All
three candidates ran for 30 epochs with seed 17, evaluated all 30 checkpoints
and 570 checkpoint/threshold pairs, passed their exit checks, and kept
Hurricane Laura at zero references and zero source reads.

| Candidate | Equal-source macro F1 delta vs R160 | Nonnegative sources | Major recall delta | Destroyed recall delta | Dangerous FN | Dice delta | Registered runner output |
|---|---:|---:|---:|---:|---:|---:|---|
| A06 balanced sampling | -0.03305 | 2/5 | +0.14493 | -0.03333 | 68 vs 88 | -0.02613 | `NEEDS FULL DATA — LARGE DETERIORATION` |
| A03 crop 90 | -0.06246 | 1/5 | +0.13768 | -0.13333 | 71 vs 88 | -0.05986 | `NEEDS FULL DATA — SEVERE-CLASS SAFEGUARD FAILED` |
| A05 shadow 10-25 | -0.01129 | 3/5 | +0.05072 | +0.03333 | 78 vs 88 | -0.03354 | `NEEDS FULL DATA — INCONCLUSIVE` |

A03 is the clearest rejection candidate: the primary metric, four of five
sources, destroyed recall, destroyed F1 and every principal segmentation
measure deteriorate, and the severe-class guardrail fails.

A05 is the strongest balanced candidate. Its primary delta remains within the
frozen B00 variability band, three of five sources are nonnegative, pooled
macro F1, weighted F1, balanced accuracy and both severe recalls improve, and
dangerous false negatives fall by 10. However, the primary mean remains below
R160, Ft Myers drops by 0.08545, Dice drops by 0.03354 and missed-building rate
increases by 0.03704. One seed therefore cannot justify `KEEP`.

## Open A06 decision-rule conflict

The overnight runner labels A06 `LARGE DETERIORATION` whenever the primary
delta is below -0.01942754 and neither severe recall guardrail fails. The
frozen registry in `configs/yolov8_uav_phase11_registry_repeat.json` is more
restrictive: a large-deterioration rejection additionally requires that
neither severe recall improve by at least 0.05 and that dangerous false
negatives do not decrease.

A06 improves major-damage recall by 0.14493 and decreases dangerous false
negatives from 88 to 68. It therefore receives `LARGE DETERIORATION` under the
runner's simplified rule but `NEEDS FULL DATA — INCONCLUSIVE` under the frozen
registry rule. The raw metrics are valid; only the formal label is disputed.
At this stage the team was waiting for Miguel to choose the controlling rule.

## Recommended next gate

- Do not spend more compute on A03.
- Resolve the A06 rule conflict before its formal closure; the conservative
  recommendation is to preserve the frozen registry rule.
- If Miguel wants to pursue the only balanced candidate, prepare paired A05
  seeds 29 and 43 against the existing paired R160 controls. This is a new
  authorization and has not been executed.
- Keep the current R160 pipeline unchanged meanwhile. Do not combine the
  treatments and do not access Hurricane Laura.

## Owner decision after review

Miguel reviewed the complete three-candidate screen on 2026-08-18 and accepted
the conservative recommendation. The pre-existing frozen registry rule remains
authoritative for A06; therefore its formal one-seed scientific label is
`NEEDS FULL DATA — INCONCLUSIVE`, while its operational pipeline decision is
`REJECT` because it lowers the primary equal-source macro F1, deteriorates three
of five sources and reduces the principal segmentation measures. No later A06
seeds are authorized.

A03 is closed as `REJECT` with no later seeds because its destroyed-class
safeguard fails and the deterioration is broad across sources and segmentation
metrics. A05 remains `NEEDS FULL DATA — INCONCLUSIVE` and is the most balanced
of the three candidates, but no seeds 29 or 43 are authorized now. It is not
added to the pipeline. The provisional pipeline therefore remains R160 with no
A06 sampling, A03 crop translation or A05 synthetic shadow. Hurricane Laura
remains sealed.
