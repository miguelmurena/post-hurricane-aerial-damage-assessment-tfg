# UAV severe positive-loss preparation — seed 17

Date: 2026-09-09. Candidate: `Y8-UAV-SEVERE-POS2-S17`.
Scientific decision: **PENDING**. This is an authorized visual review and
implementation preparation, with no new scientific training or inference.
It changes a training objective, not UAV preprocessing.

## Problem and hypothesis

The completed ordinary controls miss the severe status of 272 of 757 severe
buildings: 242 have an adequate matched mask but a nonsevere predicted class;
30 have no prediction meeting the fixed confidence/mask-matching criteria.
Of the 242 underclassifications, 222 have selected confidence at least 0.70.
Only 7 of the 272 failures have any alpha-invalid building-polygon area
(15.37–39.18% in those seven). These observations do not identify a causal
mechanism, but they motivate a classification-loss experiment more directly
than another change to image exposure.

Hypothesis: increasing the positive training penalty for major damage and
destroyed may reduce severe underclassification while preserving full
ordinary training-image coverage. No held-out improvement has been measured.
Neither prior resampling experiment establishes that all resampling methods
are ineffective: they shared the same expected tempered class exposure.

## Visual evidence

The review retains all 45 previous visual examples, with identical image
hashes. Before reading pixels, it adds the first sample hash in each
source × true severe class × ordinary-control failure-type stratum, then
deduplicates. This yields **50 images: 45 anchors and 5 additions**.
The ordinary-control outcomes are 16 underclassifications, 6 unmatched
buildings, and 28 severe flags. Each panel shows the untouched native R160
image beside the same pixels with the original saved target boundary.
All five contact sheets were visually inspected.

Observed examples include partially retained roofs and exposed structures
in Kennedy Green; neighboring structures, boats and debris in San Carlos;
roof loss, rubble and bare slabs in Ft Myers; floodwater, roof damage and
bare footprints in Ida; and roof openings, vegetation/shadows and coarse
detail in Idalia. Visible damage can coexist with a nonsevere control label.
Some bare-footprint and crowded waterfront cases cannot be reliably graded
from these crops alone. There is no demonstrated systematic crop corruption
in this small sample, and there is also no certification that all labels are
correct. Stronger loss penalties could amplify uncertain labels.

This is an outcome-stratified, unblinded illustration, not a prevalence
estimate or independent annotation audit. No labels, polygons, crops or
exclusion decisions were changed. No original GeoTIFFs or final-event data
were opened. Visual interpretation: **PASS WITH LIMITATIONS** for preparing
the controlled hypothesis, not evidence for KEEP.

Local evidence, images, complete sample identities and hashes remain under
`outputs/local_context/yolov8_uav_severe_positive_seed17/` and must not be
staged or published. `control_visual_selection.json`, `control_error_audit.json`
and `visual_review.json` specify selection, provenance and interpretation.

## One fixed treatment

Use ordinary sampling and the existing four-class order. For training only,
set the unreduced classification BCE positive weights to **[1, 1, 2, 2]**.
Two is a moderate, fixed starting intensity, not an estimated optimum, an
inverse-frequency formula, a per-source/error weight or a parameter search.

For logit `z`, the original quality-weighted soft target `y`, and class
positive weight `p`, the pointwise classification loss is:

`(1 - y) * softplus(z) + p * y * softplus(-z)`.

Retain the original sum-of-target-scores denominator and loss gains.
Assignment, box, DFL and the existing alpha-aware segmentation implementation
are unchanged. At fixed predictions, only classification loss changes;
subsequent shared-network optimization may indirectly change masks as well.
All negative class terms and nonsevere positive terms remain ordinary.

This is **not** a multiplication of the entire classification loss, symmetric
class weighting, or an exact grouped severe-versus-nonsevere objective.
The major/destroyed distinction remains. Soft targets matter: with `p=2`
and fixed `y=0.4`, the isolated BCE optimum moves from 0.4 to about 0.571.
Thus the change can affect confidence calibration and false alarms as well
as recall. There is no promise of improved held-out severe recall.

Validation uses the original unweighted loss. The custom model sets the
weighting from its train/eval state for each loss call and clears it even on
an exception. The adapter holds no model reference, preserving independent
mode handling through serialization and EMA copying. Historical trainer,
metric and RFS source files remain unchanged.

## Controlled comparison and pending decision wording

Keep R160, original polygon with zero margin, RGB/255, the registered alpha
rule, all four classes, zero augmentation, CPU, batch 16, workers 0, seed 17,
fresh original pretrained weights, 30 epochs and the five strict held-out
orthomosaic folds. Reuse the five verified ordinary controls. Evaluate only
epoch 30 with confidence 0.50 and alpha-aware mask IoU 0.50. Do not choose
weights, thresholds or checkpoints from the new held-out outcomes.

Proposed budget: five new training runs, zero new controls, 150 total epochs,
389,040 presentations, 24,390 batches and 6,672 optimizer updates with the
same partial batches and accumulation schedule. Historical controls took
267.53 training minutes in total. Approximately 4.5 hours plus evaluation is
a planning estimate; this loss's actual overhead has not been measured.

The earlier records leave two definitions unresolved: binary severe recall
versus mean exact major/destroyed recall, and pooled versus equal-source
macro F1. Miguel was asked to confirm the prospective recommendation:

- Primary: pooled binary severe recall must increase; major ↔ destroyed
  still counts as a severe flag. Its dangerous-FN count must decrease for
  this identical population (the same safety endpoint, not extra evidence).
- Equal-orthomosaic mean macro F1 must not fall by more than 0.01.
- Preserve the proposed exact-class/source recall guardrail: no drop worse
  than 0.05 where the true class has at least 20 examples; smaller cells are
  descriptive. Report per-class and per-source outcomes in all cases.

**No answer has been recorded; these remain recommendations, not an adopted
decision rule.** Config fields remain null/pending. Do not infer acceptance
from elapsed time or silently choose a definition. The historical RFS
decision remains PENDING in its frozen record, with all four conditional
screens REJECT. Do not revise historical configs to resolve a new proposal.

Report macro/weighted F1, balanced accuracy, per-class precision/recall/F1,
confusion matrices, severe FN subtypes, false severe flags, calibration when
viable, mask IoU/Dice and coverage/missed-building rates, by source/event
and modality. Keep the same visual examples for any later candidate result.
These development folds have informed this hypothesis; they are not a new
untouched test set. A favorable one-seed screen remains provisional and
requires later confirmation; it cannot establish unseen-event performance.
Laura remains sealed throughout preparation and development.

## Verification and execution boundary

`preparation_audit.json` verifies all 9,726 original RGB/label/validity assets,
3,242 original target masks, source/group separation, frozen control evidence
and historical RFS source hashes. Actual model-free TRAIN and VALIDATION
loaders match the original dataset order and first batches bit for bit,
including RGB/255 and validity. Thirty ordinary sampler index permutations
per loader preserve each identity once per epoch. This is not a measurement
of the future training stream.

Synthetic tests exercise the actual pinned assignment and segmentation
criterion: positive-only and soft-target gradients, unchanged nonclassification
losses at fixed predictions, zero invalid-mask gradient, background-only
equivalence, train/eval gating, failure cleanup, serialization/deepcopy,
trainer dispatch, preparation gates and deterministic visual selection.
Existing alpha and error-review regression checks are also run. Test evidence
is local `tests.log`; no dataset optimization or model inference is involved.

The preparation entry point cannot train or infer. It does not supply an
authorized execution launcher. Before scientific execution, resolve the
metric wording, complete the guarded runtime orchestration with actual
image/optimizer/loss-mode tracing, and record explicit authorization for
the five runs and fixed evaluations. No automatic timing run, later seed,
partial-run retry, external service, data download or deployment is authorized.

Files added: `configs/yolov8_uav_severe_positive_seed17.json`,
`scripts/yolov8_uav_severe_positive_loss.py`,
`scripts/review_yolov8_uav_control_severe_errors.py`,
`scripts/prepare_yolov8_uav_severe_positive_seed17.py`,
`tests/test_yolov8_uav_severe_positive_loss.py`, and this document.
The decision registry and ignored operational handoff are updated separately.
