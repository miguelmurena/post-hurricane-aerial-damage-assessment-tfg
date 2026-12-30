# Five-run repeat-factor execution

Date: 2026-09-08. Candidate: `Y8-UAV-ORTHO-RFS-S17`.
Scientific decision: `PENDING`. Execution: complete (5/5); post-run review `PASS`.

Miguel explicitly requested one terminal command that performs the five proposed
trainings consecutively, including the necessary checks and fixed evaluation.
This authorizes exactly five seed-17 candidate runs and their evaluations.
The five existing ordinary-sampling controls are reused after provenance and
equivalence checks. There are no additional controls, timing runs, training
retries, seeds, parameter searches, external services, or final-event accesses.
No scientific training was launched while preparing the command.

## Scientific treatment and comparison

The [prepared proposal](yolov8_uav_repeat_factor_seed17_preparation.md) remains
unchanged. Class repeat factors are `sqrt(max(n_c)/n_c)`, using TRAIN counts
only. Each full cycle includes every training building; floor-plus-Bernoulli
repetitions are shuffled with the frozen persistent seed-17 random stream.
The cycle continues across logical epochs of exactly N presentations. Training
stops at exactly 30*N presentations, truncating only the final cycle.

The dataset-specific hypothesis is that distributing repetitions while
preserving coverage may improve on the previous replacement sampler's reduced
per-epoch coverage. This changes sample order and repetition variance, while
keeping the previous expected class exposure. It does not establish that
repetition variance caused the previous degradation or that RFS will improve
predictions. No second treatment is introduced.

All five strict leave-one-orthomosaic-out folds, R160 images, original polygons
with zero margin, alpha validity, black invalid RGB, mask loss, initial weights,
batch 16, CPU, 30 epochs, optimizer selection, learning-rate schedule, and
augmentation settings remain equivalent to the controls. Validation sampling
and image processing use the original alpha-aware trainer unchanged. Laura
remains sealed. This is development-source evidence, not unseen-event evidence.

The expected combined budget is 389,040 presentations, 24,390 batches and 6,672
optimizer updates. Runtime assertions check every actual training identity,
batch boundary, epoch, optimizer-update position and complete-stream hash.
This verification is required in the real scientific runs; model-free checks
do not substitute for observed optimizer traces.

## Metric ambiguity remains explicit

The earlier wording conflict remains unresolved: binary severe-damage safety
recall versus the mean of the two exact severe-class recalls; pooled macro F1
versus macro F1 with equal weight per orthomosaic. The clarification has been
asked again. An unanswered recommendation is not treated as an adopted rule.

The five trainings, epoch-30 evaluation, confidence 0.50 and alpha-aware mask
IoU 0.50 are identical under either interpretation. Execution therefore proceeds
under Miguel's explicit five-run authorization, and the report computes both
recall definitions and both macro-F1 aggregations. It shows all four conditional
screen outcomes, without choosing one from observed results. The formal decision
stays `PENDING` until Miguel resolves the definitions. A one-seed result cannot
produce an automatic `KEEP`, change the pipeline or authorize later seeds.

The report includes macro/weighted F1, balanced accuracy, per-class precision,
recall and F1, confusion matrices, calibration, segmentation/coverage metrics,
and breakdowns by source, event and imagery modality. The dangerous-false-negative
guardrail and exact-class recall drop of 0.05 in source/class cells with at least
20 cases are displayed explicitly. Idalia's single destroyed case remains
visible but cannot satisfy that support threshold.

## Execution and recovery

`configs/yolov8_uav_orthomosaic_repeat_factor_seed17_execution.json` records the
new authorization separately from the historical preparation configuration.
The original preparation, sequences, controls and their hashes are preserved.
The local runtime registration pins the executable implementation and inputs.

The single shell entry point checks the environment, keeps the Mac awake during
idle time with `caffeinate`, stores a terminal log, then runs the five folds in
order. It uses the existing local environment and weights, with online checks
and automatic dependency installation disabled. No activation or extra command
is necessary. The Mac must remain connected to power with its lid open and the
terminal left running. Approximately 4 h 30 min is a historical training estimate;
checks, evaluation, machine load and sampler overhead can increase wall time.

A process lock prevents concurrent launches. Completed training is reusable only
after checkpoint, configuration, training-log and runtime-trace verification.
Interrupted training is never silently resumed or repeated. A failure stops the
sequence before the next model starts. Completed prediction files can support
recovery of reporting without another training. The program synchronizes the
local plan, workflow and candidate state as work progresses.

Training checkpoints, per-building predictions, logs, the Spanish result report,
and the comparison of the same 45 frozen images remain in the ignored directory
`outputs/local_context/yolov8_uav_repeat_factor_seed17/`. The visual report uses
the previous error-review sample without selecting new cases from RFS results;
human review of new predictions remains pending. Only aggregate scientific
summaries and validation records go into the repository's report directory.

## Validation before handoff

- The real image/alpha-mask loader passes for every fold; its first training
  batch matches the frozen sequence and RGB/255 normalization exactly.
- The validation population/order and first validation batch are identical to
  the ordinary alpha-aware loader in all five folds.
- All 150 logical epochs are replayed through the real Ultralytics loader using
  identities only; all 389,040 draws and 24,390 batch boundaries match.
- Every approved image, polygon label, validity sidecar and fixed evaluation
  target is checked by hash. Buildings and source/groups remain isolated.
- Twenty-five RFS tests pass, including exact dispatch, partial batches,
  optimizer traces, changed-parameter rejection, interrupted-run refusal,
  sequential five-run orchestration, completed-training reuse, and a complete
  report fixture using saved control predictions for both conditions.
- That fixture creates no model or inference and writes only temporary test
  outputs. It is not an RFS scientific result.
- Eight existing orthomosaic-resampling tests and five alpha-validity tests
  also pass. The shell syntax and whitespace checks pass.

The terminal launch described above was completed on 2026-09-08. The current
action is Miguel's review of the result and resolution of the metric wording.
Any training retry, additional seed/candidate or final-event access still
requires separate authorization. No commit, remote operation or deployment is
part of this execution.

## Changed implementation files

- `configs/yolov8_uav_orthomosaic_repeat_factor_seed17_execution.json`
- `scripts/yolov8_uav_repeat_factor_trainer.py`
- `scripts/run_yolov8_uav_repeat_factor_seed17.py`
- `scripts/report_yolov8_uav_repeat_factor_seed17.py`
- `scripts/run_yolov8_uav_repeat_factor_seed17.sh`
- `tests/test_yolov8_uav_repeat_factor_execution.py`
- This record and `UAV_PREPROCESSING_EXPERIMENTS.md`.

The three operational handoff files and runtime audit files are updated locally
under the ignored `outputs/local_context/` directory.


## Scientific result review — 2026-09-08

Execution and independent post-run review: `PASS`. Five runs completed with
30 epochs each, fixed epoch 30 / confidence 0.50 evaluation, 3,242 paired
out-of-fold buildings, 389,040 presentations, 24,390 batches and 6,672 observed
optimizer updates. All 160 checkpoint files (30 epoch checkpoints plus last/best
per run), frozen implementation/input references and prediction hashes verified.
Training took 246.88 minutes; execution from the recorded post-preflight start
through report completion took 248.09 minutes. No model, epoch or inference was
started during this review.

| Metric | Ordinary control | Previous replacement | Repeat factor |
|---|---:|---:|---:|
| Pooled macro F1 | 0.42358 | 0.42732 | 0.45513 |
| Weighted F1 | 0.47073 | 0.46897 | 0.48509 |
| Balanced accuracy | 0.48518 | 0.46049 | 0.49295 |
| Binary severe safety recall | 0.64069 | 0.54161 | 0.59313 |
| Dangerous false negatives | 272 | 347 | 308 |
| Equal-orthomosaic macro F1 | 0.38561 | 0.38387 | 0.39554 |

RFS improves pooled macro F1 by 0.03155 and equal-orthomosaic macro F1 by
0.00993 relative to ordinary sampling. Binary severe safety recall declines by
0.04756: 449/757 severe buildings are flagged versus 485/757. Dangerous false
negatives increase from 272 to 308, while remaining 39 below the previous
replacement sampler. Exact major recall improves from 0.31957 to 0.34565; exact
destroyed recall declines from 0.68013 to 0.63973. Their unweighted mean declines
from 0.49985 to 0.49269.

| Class | Support | Control precision / recall / F1 | RFS precision / recall / F1 |
|---|---:|---|---|
| no damage | 1520 | 0.59908 / 0.68816 / 0.64054 | 0.56946 / 0.73355 / 0.64117 |
| minor damage | 965 | 0.32620 / 0.25285 / 0.28488 | 0.33062 / 0.25285 / 0.28655 |
| major damage | 460 | 0.28599 / 0.31957 / 0.30185 | 0.34641 / 0.34565 / 0.34603 |
| destroyed | 297 | 0.35563 / 0.68013 / 0.46705 | 0.47739 / 0.63973 / 0.54676 |

### Source and failure analysis

| Held-out source | Macro-F1 delta | Binary severe-recall delta | Dangerous-FN delta |
|---|---:|---:|---:|
| 1001-Kennedy-Green-Mobile-Homes.geo.tif | +0.00682 | -0.10909 | +24 |
| 1001-San-Carlos-Island.geo.tif | +0.04354 | +0.05469 | -7 |
| 1002-Ft-Myers-Beach-TFD.geo.tif | +0.02865 | -0.05025 | +10 |
| 20210902-LA-DIV-01.geo.tif | -0.02938 | -0.04865 | +9 |
| 20230830-SteinhatcheeRiver.geo.tif | +0.00002 | +0.00000 | +0 |

Three supported source/class cells breach the -0.05 exact-recall guardrail:
Kennedy destroyed (-0.25, n=24), Ft Myers major (-0.11765, n=51), and Ida
destroyed (-0.17391, n=69). Idalia destroyed remains descriptive (n=1).

Paired severe outcomes: 382 buildings flagged by both conditions, 205 missed
or underclassified by both, 67 rescued by RFS and 103 newly failed by RFS.
Of the 103 new failures, 93 are matched but underclassified and 10 are unmatched
at the frozen confidence/mask-IoU thresholds. Eighty of those underclassifications
have confidence at least 0.70. These are descriptive associations, not proof of
a causal mechanism or grounds to change the held-out threshold.

The total severe errors split into 242 underclassifications + 30 unmatched
targets for the control, and 279 + 29 for RFS. Nonsevere buildings whose matched
prediction is severe decline from 426 to 272; this is a building-level count
and excludes additional unmatched detections. This explains a precision/recall
tradeoff in the observed predictions. It does not establish that the sampler
alone would reproduce the same tradeoff under other seeds or disasters.

Overall building coverage improves from 0.97872 to 0.98242; missed buildings
decline from 69 to 57. Dice changes 0.87292 → 0.87525, foreground mean IoU
0.79400 → 0.79548, and mean IoU 0.64033 → 0.64009. Detection-calibration ECE changes
0.39614 → 0.38199 and Brier score 0.40018 → 0.38622; these are diagnostic detection
confidence measures, not calibrated four-class probabilities. Complete event,
source, modality, confusion and per-class IoU results remain in the frozen
aggregate report.

### Interpretation and gate

All four preregistered conditional rule scenarios return `REJECT`: both primary
recall definitions decline, dangerous false negatives increase, and supported
severe-class cells fail. The ambiguity in metric wording therefore does not
change the operational recommendation for this candidate. Formal decision
remains `PENDING` until Miguel resolves that wording; neither the execution
configuration nor the generated result has been rewritten to choose a rule.

Recommendation: retain ordinary R160 sampling and do not promote this exact
RFS candidate or start additional seeds on the present safety evidence. This
one-seed screen does not reject all possible resampling methods or establish
unseen-event performance. Any different experiment still requires a concrete
hypothesis, controlled comparison and separate authorization.

The same 45 R160 representative image hashes were rechecked. The generated
visual comparison remains available locally; review of the new prediction
panels is still pending and is not claimed here. Source/building/group isolation
and once-only out-of-fold coverage pass. Laura remained sealed.

### Review record and changed files

This block updated this scientific record, `UAV_PREPROCESSING_EXPERIMENTS.md`,
and the three ignored operational handoff files. Detailed independent checks
and paired error counts are in ignored
`outputs/local_context/yolov8_uav_repeat_factor_seed17/postrun_review.json`.
The short local interpretation is `review_es.md` in that same directory.
There were no implementation or evaluation changes, so existing model tests
were not rerun; actual saved-result recomputation and provenance checks passed.
No new training, threshold/checkpoint search, data rematerialization, package
installation, external service, Git mutation or deployment occurred.


## Prospective discussion — 2026-09-09 (not a selected experiment)

Following Miguel's request for next-step advice, the proposed priority is a visual review of representative ordinary-control severe underclassifications, followed by considering asymmetric positive classification-loss weighting with ordinary R160 sampling. The control has 242 matched underclassifications and 30 unmatched severe targets among its 272 dangerous false negatives. This motivates a hypothesis, not a claim of causal diagnosis or predictive improvement. The two completed samplers share expected class exposure, so their failures do not establish that every resampling approach will fail.

Local code inspection confirms that the pinned classifier uses unreduced BCE and that PyTorch supports separate positive-term weighting. This differs from multiplying the whole classification loss, symmetric class weighting, and a grouped severe-versus-nonsevere objective. An exact loss definition, strength, alpha-preserving integration and gradient checks remain to be prepared if Miguel selects this direction. False alarms and confidence calibration may worsen; erroneous labels can be amplified. Four-class reporting and the severe-class safeguards would remain required. The proposal would preserve ordinary R160 sampling, the five strict folds, seed 17, epoch 30 and threshold 0.50; no coefficient or threshold could be chosen using a held-out fold or Laura.

No new method was selected or implemented, and no training, inference or external access was authorized or performed. The formal RFS decision remains PENDING; metric wording still needs resolution before another registered experiment. Only this scientific discussion record and the three ignored continuity files changed. No tests apply to this documentation-only discussion; prior scientific validation remains intact.
