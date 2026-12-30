# Lightweight model proposal — accepted first block

Current update, 2026-09-29: Miguel selected **four-class damage category only per
building crop** and authorized the first MobileNetV3 Small block: plain R160 and
frozen H/V flips, five whole-source folds, seed 17, thirty epochs, ten trainings.
The executable protocol is [uav_mobilenet_v3_small_seed17.md](uav_mobilenet_v3_small_seed17.md).
Only this first model is authorized; the remaining shortlist is prospective.
The exact weight download requires separate explicit consent in the manual
Terminal launcher. External literature consultation and other downloads remain
unapproved and are not needed to execute the locally implemented first block.
Scientific decision remains PENDING; no scientific run has started in preparation.

The text below preserves the **earlier planning snapshot**. Its unresolved task,
zero-authorized-runs and unfrozen-recipe statements have been superseded by the
accepted first block above; its historical augmentation evidence is unchanged.

---

# Lightweight UAV model comparison — discussion draft

Date: 2026-09-29. Proposal ID: `UAV-LIGHTWEIGHT-SELECTION-PREP-v1`.
Status: **PENDING — output task and external-source consultation unresolved**.
This is authorized planning, not a frozen scientific protocol or training approval.
Machine-readable proposal: `configs/uav_lightweight_model_selection_proposal.json`.

## Decision to make first

The current UAV YOLO model predicts an instance mask, box and four-class damage
label. A MobileNet/EfficientNet image classifier predicts a label for an already
isolated building. Comparing their scores without defining a common task would
confound recognition, localization, abstention and architecture.

Two routes are presented for review; neither has been selected:

- **A — crop classification:** a four-class label/probability vector per existing
  building crop. Localization is a preceding stage whose errors are outside this
  classifier experiment. This directly studies the damage-recognition stage.
- **B — damage plus geometry:** retain an explicit mask/contour requirement.
  Compare segmentation systems with compatible targets and evaluation. Semantic
  segmentation models are not automatically equivalent to an instance segmenter;
  foreground extraction, damage aggregation and instance association must be
  registered before evaluation. Use a shared decoder when comparing encoder
  architectures, or call the study a comparison of complete systems.

The user has been asked which output is required. Historical satellite U-Net,
UAV instance segmentation and crop-classification descriptions are evidence of
past stages, not permission to silently choose a new prediction task.

## What the augmentation evidence establishes

- Strict-source flips improves pooled macro F1 in seeds 17/29 but has mixed severe
  recall and repeated destroyed-class guardrail failures. Keep both plain R160 and
  R160+flips as prospective comparison arms; neither a universal flips KEEP nor a
  transferable optimum for new models is established.
- The strict-source shadow profile and flips+brightness combination fail the
  registered severe-priority criteria. Do not include them in the proposed first
  model comparison. This is a proposed operational scope closure, preserving
  their original scientific statuses and the reviewed results.
- Small rotations **were** tested: `Y8-UAV-A01-ROT3-R160`, seeds 17/29/43, 30 epochs
  each, probability 0.5, angle uniform [-3,+3] degrees. Image, polygon and alpha were
  rotated together, fitting the full canvas inside R160. At 3 degrees the linear
  scale is 0.951506; the intervention therefore includes slight shrinking.
- Historical ROT3 mean equal-source macro F1 delta was -0.00070256; pooled macro
  F1 +0.01117327; major recall +0.01932367; destroyed recall -0.00740741; dangerous
  false negatives +1.6667; only 1/5 source means was nonnegative. It remained
  `NEEDS FULL DATA — INCONCLUSIVE` and was closed without more seeds.
- **ROT3 has not been repeated under the current whole-orthomosaic holdouts.**
  Those old results used within-source validation and checkpoint/threshold
  selection. They cannot substitute for a current strict-source test or establish
  that ROT3 could never help. No new rotation experiment is prepared here.

Sources: `reports/yolov8_uav/Y8-UAV-A01-ROT3-R160/three_seed_comparison.json`,
`docs/preprocessing/yolov8_uav_advisor_augmentations.md`, and the current strict-source
flips, shadow and brightness records in the UAV decision registry.

## Conditional classification shortlist

These are established CNN baselines available in the installed official
Torchvision 0.28.0 package. This local inventory is not an up-to-date literature
survey and does not establish state-of-the-art performance on UAV damage.

| Model | Standard pretrained model parameters | Intended role |
|---|---:|---|
| MobileNetV3 Small | 2,542,856 | First low-complexity classifier baseline |
| MobileNetV3 Large | 5,483,032 | Larger model from the same family |
| EfficientNet-B0 | 5,288,548 | Alternative architecture at a comparable parameter scale |

Counts include the original 1,000-class head; replacing it with four outputs changes
them. No model has been instantiated, timed or trained. Parameter counts do not
establish actual latency, memory consumption or training time on Miguel's Mac.

ShuffleNetV2 x1.0 is a reserve, not a fourth scheduled model. EfficientNetV2-S is
not in the first proposed block: its standard head model has 21,458,488 parameters;
its nominal Small label does not make it equivalent in size to the first three.
Local FLOP metadata use reference resolutions (224 or 384) and must not be presented
as R160 measurements. No superiority claim follows from these metadata.

If route B is selected, the local package also offers LR-ASPP/MobileNetV3 Large
(3,221,538 parameters, standard 21-class head) and DeepLabV3/MobileNetV3 Large
(11,029,328). They are conditional semantic-segmentation options, not replacements
already approved for the current instance protocol. EfficientNet-B0 would need a
specified compatible decoder; installing another library is not currently approved.

## Shared data and input controls

- Reuse the same 3,242 development buildings, 757 severe cases and five complete
  orthomosaic holdouts. Keep building/source/flight/duplicate groups isolated.
  Retain source and event identities; three sources are from Ian.
- Keep the original crop geometry, zero context margin, R160 padded canvas,
  native image content, alpha validity and strict >50% polygon-invalid rejection.
  Preserve the original validation population and all four label definitions.
- Only the second arm gets the frozen H/V flips, TRAIN only. No brightness,
  shadow, rotation, resampling, class reweighting or automatic augmentation.
- For ImageNet-pretrained classification weights, register the required mean/std
  input normalization explicitly. Do not apply the library's default resize and
  center-crop recipe blindly: that would change R160 and potentially crop away
  building evidence. Preserve the canvas and use the required channel affine
  normalization as a model-input adapter. This is distinct from auto-contrast.
- Black alpha-invalid RGB is defined before model-input normalization; it can map
  to a nonzero normalized tensor value. Do not infer validity from tensor darkness.
  Retain the validity map and audited exclusions. A crop classifier has no pixel
  segmentation loss, so IGNORE 255 must not be described as masking its class loss.
- R160 is a controlled input choice, not a claim of each architecture's optimum.
  Any resolution change belongs to a separately registered later comparison.
- Laura stays sealed through selection, hyperparameters, loss and threshold work.

## Proposed comparison order and compute scope

The classification route would compare three models × two augmentation arms ×
five folds × seed 17 = **30 training runs**, each proposed at 30 epochs. These are
planned counts only: **zero runs are authorized**. Use a staged launch: first the
MobileNetV3 Small pair across all five folds (ten runs), review validity and cost,
then consider the other two architectures. Do not select a convenient single fold
or claim a complete architecture ranking from the first model alone.

Before any scientific run, separately authorize the exact weight download and a
small technical/timing check. Verify local initialization hashes, model head,
finite loss, gradients, masks/labels, data order and transforms. A timing check
is for feasibility, not selecting hyperparameters against validation performance.
The standard Torch Hub checkpoint cache contains no downloaded candidates; no
system-wide inventory or download has been performed.

Freeze one shared training recipe before comparing architectures: CPU/determinism,
native ordinary sampling, batch 16 if feasible, proposed 30 epochs and epoch 30
checkpoint, same class objective, optimizer, learning-rate schedule and seeds.
The exact optimizer/LR schedule is not selected in this draft. Equal epochs are
not equal compute: record wall time, peak memory, parameter count and per-crop
latency under the same measurement conditions. Do not reuse the old YOLO automatic
optimizer choice as if it were a fixed recipe for unrelated architectures.

Confirm only one or two strongest complete model+augmentation pipelines with
seeds 29/43, subject to separate authorization and a preregistered confirmation
rule. Selecting a pipeline after this screen makes its apparent advantage
optimistic; repeat seeds measure seed variation on the same development data,
not independent-event generalization. Later Optuna tuning requires a bounded
budget and grouped inner development validation that excludes each outer fold.
These repeatedly used outer sources are development diagnostics, not an untouched
estimate of model-selection performance. No adjustment uses Laura.

## Outputs and fair evaluation

For route A, propose four-class argmax predictions for every crop, reporting class
precision/recall/F1, macro/weighted F1, balanced accuracy, confusion matrix,
binary severe recall, severe misses, severe precision/false-alert count and
calibration. Report pooled, equal-source, source, event and UAS slices. Record
both augmentation arms for every architecture, not only the favorable one.

Carry forward the intent of the severe-priority safeguards prospectively:
strict improvement in severe recall, no added severe misses, equal-source macro
F1 drop no worse than 0.01 and major/destroyed exact-recall drop no worse than 0.05
in supported source/class cells (n>=20). Confirm comparator and endpoint before
freezing these rules for the new task. Do not relabel existing YOLO mask-matched
recall as classifier-only recall. A classifier always assigning a category and
a detector allowed to miss a building have different failure modes.

The current YOLO results remain historical system references, not rows in a
common architecture leaderboard. Any direct cross-task comparison needs an
explicit prediction-only crop decision, fixed abstention treatment and identical
denominators. It must never use the ground-truth mask to choose a prediction at
inference. A segmentation route also requires per-class IoU, mean/foreground IoU,
Dice, coverage and missed-building rate, plus a fixed building-label aggregation.
No evaluator or operational threshold is changed by this proposal.

## Loss functions: define the objective before a grid

For classification, categorical cross-entropy is proposed as a common initial
baseline, subject to review. The requested MSE, RMSE and focal comparisons remain
on the discussion list; they are not silently dropped or activated. Define their
inputs/targets and reduction before execution:

- Applying MSE/RMSE to one-hot targets and four class probabilities is different
  from regressing numeric damage IDs 0–3. The latter assumes class distances and
  changes the model output and decision rule; it needs an explicit choice.
- RMSE must specify whether the square root is applied before or after batch
  reduction, its numerical epsilon and how gradients are handled near zero.
- Focal must specify multiclass formulation, gamma and any alpha/class weighting;
  reweighting changes more than the loss name.

Do not multiply the first architecture screen by a loss grid. Compare losses
later under one defined output and fixed controls, recognizing that architecture
rankings may depend on loss. Monitor training and validation trajectories, but do
not require validation loss to reach zero or compare numerical loss magnitudes
across unlike definitions. No post-outcome best-checkpoint selection is permitted.

## Pending decisions and preparation validation

1. Miguel: category only, category plus contours, or both routes for advisor review.
2. Permission to read official public papers/docs; requested, not yet answered.
3. Freeze the chosen route, common endpoint, loss recipe and bounded first block.
4. Separately approve exact pretrained-weight download, technical run and training.

This planning request authorizes none of steps 3–4 automatically. No new dependency,
weights, data, model instance, training, inference, threshold or final-event access.
Official metadata were read locally; public literature claims remain unverified.
Only documentation/proposal consistency checks apply; no executable pipeline changed.
All private continuity notes and local inventory stay in ignored local context.

## Preparation completion and changed files

Local static metadata and source hashes verified for the three main classifiers,
two reserves and two conditional segmentation options. The source fingerprint
and exact historical ROT3 statistics were cross-checked; planned counts are
3 × 2 × 5 = 30, with a first proposed block of 2 × 5 = 10. Every execution,
download, external-research and final-event permission remains false.
No scientific efficacy test applies to this documentation-only planning block.
No source data or generated image was read or added; existing split audits are
referenced, not represented as a new dataset audit. No implementation changed.

Versionable files changed in this block:

- `docs/preprocessing/uav_lightweight_model_selection_proposal.md` (new draft).
- `configs/uav_lightweight_model_selection_proposal.json` (non-executable proposal).
- `UAV_PREPROCESSING_EXPERIMENTS.md` (additive planning and ROT3 clarification).

The four ignored continuity records and ignored local metadata/validation records
were updated separately. Earlier scientific configurations, models, predictions
and unrelated local changes are preserved. No Git/remote or publishing action.
