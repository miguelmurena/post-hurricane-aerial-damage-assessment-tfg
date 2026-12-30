# Proportional stratified bootstrap: first five-run execution block

Date: 2026-09-11. Pilot: `Y8-UAV-BOOTSTRAP-PILOT-S17`.
Parent experiment: `Y8-UAV-STRATIFIED-BOOTSTRAP`.
Status: **EXECUTION READY, NOT STARTED BY THE ASSISTANT**.
Scientific decision: **PENDING**.

Miguel accepted the 25-new-training comparison, requested blocks no longer
than five hours, and asked to start with the five individual pilot models
from his terminal. This authorizes preparing and delivering the first-block
launcher; it does not request that the assistant start training now.

## Scope and prospective decision rule

The accepted overall plan is 15 bootstrap members and 10 new ordinary
members, reusing the five exact seed 17 ordinary controls. Three members per
condition/fold use seeds 17, 29 and 43. The manual blocks are:

| Block | Condition | Seed | New trainings |
|---|---|---:|---:|
| 1, this command | Proportional stratified bootstrap | 17 | 5 |
| 2 | Proportional stratified bootstrap | 29 | 5 |
| 3 | Proportional stratified bootstrap | 43 | 5 |
| 4 | Ordinary control | 29 | 5 |
| 5 | Ordinary control | 43 | 5 |

No invocation of the first-block command advances to another block. The
overall plan has been accepted; subsequent blocks need their own prepared
manual launch, not another request to approve the same 25-run plan. A change
of methodology, partial-training restart/resume or new external action is
outside this first-block authorization.

Following acceptance of the preceding recommendation, the prospective rule
is now fixed to **pooled binary severe safety recall** and a floor of
**-0.01 absolute equal-orthomosaic mean macro F1**. Severe safety recall must
improve and dangerous false negatives must not increase. The existing exact
major/destroyed source/class safeguard remains: no recall decline greater
than 0.05 in cells with at least 20 cases. Smaller cells are reported without
enforcing that safeguard. A 1e-12 numerical tolerance applies to inclusive
floor boundaries, not to the requirement for improvement.

The acceptance concerns future bootstrap evaluation. Historical records and
their original decisions/wording are preserved; neither prior resampling
result is retrospectively selected to define this rule.

## Unchanged scientific implementation

Use the five frozen strict leave-one-orthomosaic-out folds, exact original
R160 images/labels/alpha masks, four classes, no augmentation and the original
alpha-aware model/loss. Each seed 17 member uses its already prepared fixed
TRAIN source/class bootstrap bag. N presentations per epoch, 30 epochs,
batch 16, partial batches, AdamW resolution and gradient accumulation match
the ordinary controls. No severe-positive loss is combined with bootstrap.

Select epoch 30 (`epoch29.pt`) and operational confidence 0.50 in advance;
retain confidence floor 0.001, alpha-aware matching IoU 0.50, box NMS 0.70,
retina masks and max 300 detections. Do not select `best.pt` or tune on the
held-out source. Each member starts from the original pretrained checkpoint,
never a previous experimental checkpoint. Laura remains sealed.

The runtime validates the actual ID stream and all 6,672 optimizer updates
across five runs. A completed training requires its full trace, 30 loss rows,
30 epoch checkpoints plus last/best checkpoint hashes, and matching execution
configuration. No automatic NaN recovery, replay, retry or partial resume.

## Five-hour window and continuation

The supervisor includes preflight, training, fixed evaluation and reporting
within one invocation. It sets a 18,000-second budget, stops work 30 seconds
before the outer limit, sends termination to the child process group and
allows at most ten seconds of graceful shutdown before forced termination.
Training/validation batch callbacks also check the deadline. The supervisor
exists because native operations may delay Python callback execution.

Before starting a new training, require remaining time of at least 1.10 times
that fold's historical control training time plus 120 seconds. This is an
admission estimate, not a completion guarantee. If a training does not fit,
leave it NOT_STARTED and use remaining time for evaluations of completed
models. Evaluate only while at least 180 seconds remain, and start final
aggregation only with at least 60 seconds remaining. The supervisor still
enforces the deadline if these estimates are optimistic.

Historical training alone totals 267.53 minutes (4.46 h). Fixed evaluation,
preflight and new overhead are additional; **the first invocation may not
finish all five trainings/evaluations**. Mac load, thermal behavior or manual
sleep can also affect duration. The terminal and lid must remain open;
`caffeinate -i` prevents idle sleep while the command runs.

Re-running the same command creates a fresh five-hour window for only the
remaining work in this pilot. It verifies/reuses completed trainings and
evaluations, without starting another member or repeating trained models.
An interrupted training with no verified completion marker is blocked for
review. Its artifacts are retained, and are not silently resumed, deleted,
declared complete or used as the final epoch 30 model. Completed evaluations
with missing or changed artifacts fail verification rather than being
silently regenerated. Incomplete fixed evaluations may finish from the same
verified epoch 30 checkpoint. A process lock prevents concurrent invocations.

## Ensemble protocol frozen before observing the pilot

The individual pilot does not evaluate aggregation. Its score cannot accept
or reject the untested ensemble hypothesis, select seeds/bags or change the
registered fusion rule. The execution config records
`Y8-UAV-BOOTSTRAP-ENSEMBLE-v1` for the later matched comparison:

- Use all three members from the same held-out fold for each condition.
- Retain native masks/boxes and four sigmoid class scores for each retained
  detection; do not treat a winning class as a complete probability vector.
- Associate detections class-agnostically with raw binary-mask IoU >=0.50,
  deterministic confidence/seed/index ordering, a fixed highest-confidence
  anchor and at most one detection from each member in a cluster.
- Average all four scores over three members, with zero scores for a missing
  detection; select the highest mean score, breaking class ties by class ID.
  These are scores, not a guarantee of calibrated probabilities.
- Average matched boxes and use the majority of matched masks, including
  pixel ties at 0.50; apply same-class box NMS 0.70 and the fixed final cutoff.

The same rule applies to bootstrap and ordinary ensembles. Its missing-member
penalty may lower recall; it must be evaluated without post-pilot threshold
tuning. Neither targets nor correctness may enter fusion. Existing compact
prediction caches lack the required masks/full scores, so later inference
must recover them with verified native-predictor parity. The fusion adapter
and synthetic parity tests remain pending **before ensemble execution**;
they are not used by the current individual-model pilot. Any later necessary
semantic amendment must be versioned and disclosed, not silently attributed
to this preregistered rule.

## Evidence and delivered command

48 tests pass: 14 new execution/deadline/report tests, 17 bootstrap sampler/
adapter tests, 12 frozen sampler regressions and five alpha-validity tests.
They exercise forced child termination, admission boundaries, interrupted
training refusal, continuation without duplicate training, exact run scope,
artifact tampering, missing completed evaluations, metric floors and a full
3,242-building report fixture using saved controls on both sides. Synthetic
fixture outputs are not scientific results; no models or new inference are
used by these tests.

The real model-free execution preflight passes all five folds: 9,726 input
files, 3,242 original targets, exact source/group isolation, control metric
reconstruction, real fixed-bag index replay and first-image TRAIN/VAL checks.
The immutable local runtime registration pins 89 code/config/input files.
Full scientific runtime traces remain to be observed after Miguel launches.

From the repository root, the single entry point is:

```bash
/bin/bash scripts/run_yolov8_uav_bootstrap_pilot_seed17.sh
```

The user-facing handoff supplies an absolute path, so it also works from a
different terminal directory. No downloads, installations, Git mutations or
deployment are part of this command.

All logs, checkpoints, individual predictions, figures and reports remain
ignored under `outputs/local_context/yolov8_uav_bootstrap_pilot_seed17/`.
`estado_es.md` describes partial progress; `resultado_es.md` and `summary.json`
appear when all five fixed evaluations finish. Required classification,
segmentation, per-source/event, confusion and calibration metrics are
reported alongside the same 50 representative images. Human visual review
of new predictions remains a later review step. The scientific registry and
local handoff receive completion/progress records without changing Git state.

## Files changed and remaining work

New: `configs/yolov8_uav_bootstrap_pilot_seed17_execution.json`,
`scripts/yolov8_uav_bootstrap_pilot_runtime.py`,
`scripts/run_yolov8_uav_bootstrap_pilot_seed17.py`,
`scripts/run_yolov8_uav_bootstrap_pilot_seed17.sh`,
`scripts/report_yolov8_uav_bootstrap_pilot_seed17.py`,
`tests/test_yolov8_uav_bootstrap_pilot_execution.py`, and this document.
Updated: UAV scientific registry and ignored local execution plan,
candidate workflow/state and advisor-context note.

No earlier sampler/trainer/report or preparation artifact was modified.
No scientific training was launched while preparing this command. Next
action: Miguel runs the command; then review its complete or partial result.
The remaining twenty trainings and ensemble inference are later blocks.

## Numerical post-run review (2026-09-11)

The five authorized seed 17 pilot trainings and five fixed evaluations completed
in one invocation, 14,920.96 seconds (4 h 8 min 41 s), within the five-hour limit.
Training itself took 246.92 minutes. Post-run verification passes all 89 registered
hashes, 9,726 input files, 3,242 original targets, 160 checkpoint hashes, sequential
30-epoch logs and 6,672 actual optimizer updates. Paired control arguments and
source/group isolation match. Full metrics and the selected decision rule were
recomputed exactly from the saved predictions; no model or new inference was used.

| Measure | Ordinary control | Individual bootstrap |
|---|---:|---:|
| Pooled macro F1 | 0.42358 | 0.40625 |
| Equal-source mean macro F1 | 0.38561 | 0.36481 |
| Binary severe safety recall | 0.64069 | 0.54029 |
| Dangerous false negatives | 272 | 348 |
| Exact major recall | 0.31957 | 0.21739 |
| Exact destroyed recall | 0.68013 | 0.63636 |

All four selected safeguards fail: primary recall declines, equal-source macro F1
falls by 0.02080 (beyond the permitted 0.01), dangerous false negatives increase,
and five supported source/class recall cells breach the 0.05 decline limit.
Individual pilot screen: **FAIL_REGISTERED_CRITERIA**. The ordinary control remains
the reference; no bootstrap member is promoted.

The paired error decomposition is 133 new severe-flag failures and 57 recoveries,
net +76. Underclassified severe buildings increase 242 → 312; unmatched severe
buildings 30 → 36. Total unmatched buildings slightly decrease 69 → 65, so the primary
regression is severity assignment rather than a general loss of building coverage.
Nonsevere buildings assigned a severe class by the matched prediction decrease
426 → 238; this reduction does not meet the recall-first objective. These are
matched-building outcomes, not all detection-level false positives.

Dangerous-FN changes by held-out fold are Kennedy Green +45, San Carlos -7,
Ft Myers +21, Ida +18 and Idalia -1. The behavior is heterogeneous and does not
establish a causal explanation for the regression. Fixed bootstrap membership
reduces distinct TRAIN coverage, but this pilot alone cannot prove that coverage
loss caused these outcomes.

The parent scientific decision stays **PENDING** because the three-member ensemble
has not been evaluated. The accepted plan has 20 new trainings remaining in
separate manual blocks; the next planned block is the five seed 29 bootstrap
members. Do not change seeds, bags, thresholds, weights or fusion based on the
pilot. No subsequent block has been prepared/launched by this numerical review.
The same 50 visual inputs remain unchanged; human review of the new prediction
panels is still pending and is not claimed by numerical verification.

Evidence: ignored `outputs/local_context/yolov8_uav_bootstrap_pilot_seed17/postrun_review.json`.
No executable code changed in this review, so no new unit-test run was needed;
verification exercised the frozen runtime validators and full metric reconstruction.
Local handoff counters that still referred to preparation zeros were labeled as
historical preparation values, and the five-run authorization was marked consumed.
No new model, training, inference, external access, final-event read, Git mutation
or deployment occurred.
