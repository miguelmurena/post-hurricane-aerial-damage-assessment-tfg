# First lightweight classifier block: MobileNetV3 Small

Date: 2026-09-29. Experiment: `UAV-MNV3S-R160-FLIPS-S17`.
Scientific decision: **PENDING**. Execution: **10/10 trainings and evaluations complete; independently reviewed on 2026-09-30**.

Completion review: all 300 epochs, 48,780 optimizer steps and 778,080 training
presentations verified. All original checkpoint/trace/prediction hashes pass;
independent arithmetic reproduces pooled, source, event and UAS metrics,
calibration and the registered safeguards. Paired initialization and sample
orders are identical. The completed block's execution authorization is consumed.

| Metric | Plain R160 | R160 + H/V flips |
|---|---:|---:|
| Pooled macro F1 | 0.548448 | 0.548460 |
| Weighted F1 | 0.579800 | 0.579338 |
| Balanced accuracy | 0.558388 | 0.542528 |
| Binary severe recall | 0.656539 | 0.607662 |
| Severe misses | 260 | 297 |
| Severe false alerts | 314 | 237 |
| Equal-source macro F1 | 0.484036 | 0.480362 |

Flips fails 3/4 prospective criteria. Among 757 severe buildings, 60 are recovered
but 97 are lost with flips:37 more misses. Exact destroyed recall drops from
0.643098 to 0.572391;6/9 supported source/class cells exceed the allowed recall
drop. Fewer false alerts and improved minor-class recall do not satisfy the
registered severe-priority rule. Operational recommendation: do not adopt flips
for this model/recipe from this seed; retain plain as a provisional reference.
This is not a universal rejection of flips or a direct comparison with YOLO.

All ten loss curves have their minimum validation CE at epoch 1–4 followed by
higher validation loss while training loss decreases. This is consistent with
overfitting/source shift and excess confidence; it does not establish an exact
cause or optimal stopping epoch. The registered epoch 30 results are preserved.
Pooled ECE is 0.31354/0.30253 and mean confidence is 0.90145/0.88242 versus accuracy
0.58791/0.57989 for plain/flips. No earlier checkpoint has been rescored or selected.

Before another architecture block, the review recommends PREPARING a grouped
inner-validation training/selection rule using only outer-TRAIN sources. This
would require a separately approved protocol and a new Small baseline under any
changed common recipe; it is not authorized or implemented by this review.
Laura stays sealed. One seed and reused development sources limit inference.
Local evidence: `outputs/local_context/uav_mobilenet_v3_small_seed17/completion_review_20260930/`
(`validation.json`, `validate_completion.py`, `revision_es.md`). The original
runtime artifacts and scientific code/config remain unchanged. Earlier entries
below preserve the preparation and execution history.


Latest owner instruction, 2026-09-29: remove the five-hour limit and finish this
block in one manual invocation. The launcher now waits until all ten registered
runs and their evaluations/report are complete, or an error/manual interruption
occurs. It retains completed-run reuse and refuses partial-training retries.
No additional architecture, seed or run is authorized. Scientific settings are
unchanged; only `block_budget` and orchestration/provenance handling changed.
Three original completion records remain immutable and explicitly pinned to
their archived config/registration. Tests cover preservation of those records,
rejection of scientific changes, and continuation beyond five simulated hours.

Latest progress, 2026-09-29: Kennedy Green plain/flips and San Carlos plain
completed all 30 epochs and fixed evaluation. Their checkpoint, trace and
prediction hashes and cached metrics were verified. No training is partial.
Seven runs remained at that pause. The later owner instruction above removes
the window for the next invocation; San Carlos flips is still next. This paragraph
and earlier preparation updates below are retained as historical context.

Update after the initial preparation, 2026-09-29: Miguel authorized the exact
checkpoint download by typing `DESCARGAR`. A missing Python default CA store
caused the first attempt to fail before training. The launcher now supplements
default trust with the already installed `certifi` roots, preserving certificate
and hostname verification. The same saved consent is reused only for the exact
URL, destination and size bound. No package or system setting was changed.
The approved checkpoint was then downloaded and strictly loaded successfully;
four-class output on synthetic input passed. No scientific epoch has started.
This supersedes the pending-weight statements in the preparation snapshot below.

Miguel selected **damage category only for each existing building crop** and
authorized the first block. This resolves the output-task question in
`uav_lightweight_model_selection_proposal.md`. The three-model shortlist is a
staged proposal; only MobileNetV3 Small is executable in this block.

## Question and interpretation

Can a small pretrained image classifier recognize the four UAV damage categories,
and do the exact horizontal/vertical flips improve severe-damage recognition
without unacceptable source/class regressions? The hypothesis is that exact
reflections reduce orientation shortcuts while preserving building evidence.

Two freshly trained arms use the same model, pretrained weights, head initialization,
sample order, optimizer, loss and development folds. The sole treatment difference
is the previously frozen TRAIN-only H/V flips. Neither a general flips KEEP nor
MobileNet superiority follows from the prior YOLO results. No brightness, shadows,
small rotations, resampling or rejected preprocessing is added.

This is four-class classification of already available building crops. It does
not measure building detection, crop localization quality, masks or contours.
Every validation crop receives one category. Historical YOLO scores include
instance matching and abstention, so they are not rows in a common classifier
leaderboard. The change of task was explicitly selected by Miguel.

## Frozen data and model recipe

- Reuse all 3,242 development buildings, including 757 major/destroyed cases,
  in the five frozen whole-orthomosaic folds. Each building is held out once
  per arm. Preserve building, source and duplicate-group isolation.
- Three sources are from Ian; Ida and Idalia each have one source. This is
  development under held-out sources, not uniformly held-out disaster events
  or an unbiased final assessment after repeated development. Laura stays sealed.
- Preserve existing 160×160 padded RGB canvases, original crop geometry and
  labels. Enforce alpha validity and black invalid RGB before normalization.
  The upstream rejection boundary stays strictly >50% invalid building polygon.
- Divide by 255, then use channel mean `[0.485, 0.456, 0.406]` and standard
  deviation `[0.229, 0.224, 0.225]`. No resize, center crop or auto-contrast.
  Invalid black becomes the corresponding normalized channel value; it is not
  reinterpreted as valid. There is no per-pixel classification loss to mask.
- Official installed torchvision 0.28.0 `mobilenet_v3_small`, original ImageNet1K
  V1 weights, replace the 1,000-output head with four outputs. Fine-tune all
  parameters, including normal training-mode BatchNorm. Dropout 0.2.
  Four-class parameter count: **1,521,956**.
- CPU float32, four Torch threads, deterministic algorithms, seed 17, batch 16,
  zero workers, no AMP, no gradient accumulation, keep the final short batch.
- Unweighted categorical cross-entropy, no label smoothing. AdamW LR 0.0003,
  weight decay 0.0001, betas(0.9,0.999), epsilon 1e-8, `foreach=False`.
  CosineAnnealingLR over 30 epochs to eta_min0.000003, stepped after each epoch.
  These are prospective common baseline settings, not tuned UAV optima.
- Ordinary sampling without replacement, exactly one presentation per training
  building per epoch. Sort sample IDs; each epoch uses a separate `torch.randperm`
  generator seeded with `17 + zero_based_epoch`. Both arms share that order.
- Only the flips arm uses independent H/V probability 0.5. Its namespace, sample ID,
  seed and zero-based epoch match the frozen historical flip decisions exactly.
  It consumes no global Torch RNG; validation remains unaugmented.
- Thirty epochs and the epoch 30 checkpoint for every run; no early stopping or
  retrospective best-checkpoint selection. Log training and validation CE every
  epoch. A validation loss of zero is not a prerequisite for comparison.

Run order is plain then flips for each of the five frozen folds: **ten trainings
and ten fixed evaluations**. Each arm has 389,040 training presentations and
24,390 optimizer steps; the block has 778,080 presentations and 48,780 steps.
These budgets belong to this classifier, not the historical YOLO accumulation
schedule. All 30 epoch state dictionaries are retained locally per run.

MSE, RMSE, focal loss, Optuna, alternative architectures and additional seeds
remain separate later comparisons. This block does not settle loss selection.

## Evaluation and prospective safeguards

Argmax of the four probabilities chooses the class, with the first index breaking
ties. No confidence threshold, IoU requirement or abstention is added. Binary
severe prediction means that the argmax class is major or destroyed; confusing
major with destroyed is an exact-category error but not a binary severe miss.

Report macro F1 over the fixed four labels, weighted F1, balanced accuracy, class
precision/recall/F1/support, 4×4 confusion matrix, severe recall/precision, severe
misses and false alerts. Undefined per-class ratios use zero; balanced accuracy
averages recall only over classes with positive support. Undefined binary severe
recall/precision use JSON null. No sample or minority class is silently dropped.

Calibration includes 15 equal-width confidence ECE bins, multiclass Brier score
(mean of the sum of four squared errors) and NLL (probability floor 1e-12).
Report pooled, equal-source, source, event and UAS summaries; all inputs here are
UAV/UAS, so this does not establish satellite performance.

For flips versus the new MobileNet plain arm, require all of:

1. Strictly higher pooled binary severe recall.
2. No increase in binary severe false negatives.
3. Equal-source mean macro F1 delta at least -0.01.
4. Exact major/destroyed recall delta at least -0.05 in each source/class cell
   with support at least 20.

These are prospective safeguards, not statistical significance tests. Every
single-seed outcome remains **PENDING** for review. Passing recommends considering
multiseed confirmation; failing recommends not adopting flips from this screen.
The script never authorizes another model, seed, candidate or loss.

## Local initialization and download consent

The exact official checkpoint is
`https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth`
(approximately 10 MB). No download occurred during preparation. The launcher
describes the destination and asks Miguel to type `DESCARGAR` before the one
network request, as required by AGENTS.md. Any other answer stops before training.
No dependency installation, project-data upload or other external request occurs.

Download redirects are rejected; enforce a15 MB ceiling and bounded timeout,
verify official SHA256 prefix `047dcff4`, then pin the full SHA256 locally before
any training. Existing registered local weights are reused only if hashes match.
Load with `weights_only=True`, validate the original state dictionary strictly,
replace the head, then check finite four-class output on synthetic tensors.
There is no fallback to random scientific initialization. The actual pretrained
file and that check were pending at initial preparation; both now pass as recorded
in the update above and the local `ssl_repair_validation.json`.

## Manual command and completion of the fixed block

From Miguel's Terminal:

```bash
bash "/path/to/research-workspace/scripts/run_uav_mobilenet_v3_small_seed17.sh"
```

Keep the Mac plugged in with its lid and Terminal open. The wrapper uses the
existing `.venv`, saves a terminal log, and uses `caffeinate -i` when available.
Nothing runs scientifically merely from creating or testing these files.

There is no elapsed-time limit or time-based admission check. The supervisor
waits for completion with no timeout. A manual Ctrl+C still terminates the worker,
allowing ten seconds for shutdown before forced process termination if needed;
this shutdown grace is not a training time cap. A nonblocking lock prevents two
launcher instances for this same block. It cannot
prevent a different assistant or unrelated training job; follow the repository's
one-assistant-at-a-time rule.

The manual command verifies and reuses completed training/evaluations, then
finishes all pending work within the original ten runs. A partial training is never automatically
resumed or retrained; it blocks for review. Interrupted fixed evaluations may be
rerun from the verified epoch 30 model. A changed source/config/data hash blocks.
The sole registered exception preserves the three original complete runs from
the five-hour implementation: config equality is required for every field except
`block_budget`, prior config/registration hashes are checked, and each accepted
original completion file has a pinned hash. Unregistered or altered prior runs
are rejected. New runs use the new config/registration hashes. No original model,
prediction, curve or completion file is rewritten during this migration.

Outputs remain in ignored `outputs/local_context/uav_mobilenet_v3_small_seed17/`:

- `estado_es.md` and `block_status.json`: progress or reason for stopping.
- `resultado_es.md`, `summary.json`, `loss_curves.png`: final report and curves.
- `runs/`: epoch checkpoints, losses, predictions and completion hashes.
- `runtime_registration.json`, `execution_preflight.json`, `input_audit.json`:
  implementation, data and transform evidence.
- `weight_download_authorization.json`, `weight_registration.json`,
  `pretrained_model_check.json`: created at the consent/initialization stage.

Require 3 GB free at preflight. Record parameter count, training wall time,
process peak RSS (cumulative process maximum, not isolated per-model allocation),
and CPU batch 16 pipeline milliseconds/crop. The latter includes normalization
and probability collection and is not single-image serving latency.

## Preparation validation and limitations

Offline preflight rechecks frozen manifests, the original grouping audit and all
9,726 unique image/validity/label files. It verifies 3,242 canonical RGB canvases,
label consistency, alpha rules and exactly-once held-out membership. No Laura
source is opened. This reuses the registered source/flight/duplicate grouping;
it does not invent a new geographic deduplication assessment.

Input audit checks 12,968 reversible reflections and 97,260 exact matches to the
historical flip RNG, plus normalization round trips. Five visual sheets use the
same 20 representative crops (lowest ID per source/class, independent of any
prediction), showing original/H/V/H+V. Review found preserved full canvases,
black invalid fill and building details; heterogeneous source resolution remains.

Tests exercise independently hand-calculated metrics/calibration, severe-label
semantics, absent classes, invalid/duplicate probabilities, paired guardrails,
normalization, flips, deterministic sampling, the real architecture's forward
and backward paths, finite gradients, synthetic 30-epoch checkpoint/evaluation I/O,
hash tampering, validation without augmentation, download refusal, the ten-run
limit, completed-run reuse, partial-run refusal and manual process termination.
Synthetic fixtures are software tests, not UAV efficacy evidence.

Pretrained-file compatibility, actual UAV convergence, runtime feasibility and
comparative performance are not claimed verified until the manual execution.
No current architecture ranking, augmentation KEEP or final-event claim is made.

## Files changed for this block

New config: `configs/uav_mobilenet_v3_small_seed17.json`.
New code: `scripts/uav_mobilenet_classifier.py`,
`scripts/run_uav_mobilenet_v3_small_seed17.py`,
`scripts/run_uav_mobilenet_v3_small_seed17.sh`,
`scripts/audit_uav_mobilenet_v3_small_seed17.py`.
New tests: `tests/test_uav_mobilenet_v3_small_seed17.py`.
This protocol plus the previous proposal/config and the formal UAV registry
record the accepted scope. Four ignored continuity records and ignored technical
evidence are updated separately. Historical experiment code/configs and unrelated
local changes are preserved. No Git mutation, remote operation or deployment.

The owner-authorized unlimited-execution revision updates the execution config,
Python runner, shell launcher, classifier provenance validation, targeted tests,
this protocol and the formal registry. Local continuity and
`unlimited_execution_validation.json` record 28 passing tests, the unchanged
scientific recipe, and unchanged hashes of all three completed runs' artifacts.
