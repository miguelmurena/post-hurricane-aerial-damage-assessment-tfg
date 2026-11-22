# UAV proportional stratified training bootstrap — preparation

Date: 2026-09-11. Candidate: `Y8-UAV-STRATIFIED-BOOTSTRAP`.
Scientific decision: **PENDING**. Miguel selected this method for preparation.
Scientific run count, decision-metric wording and execution registration are
still pending. No new pretrained model, scientific training or inference has
been started. This changes TRAIN sampling, not preprocessing or the loss.

## Problem and hypothesis

The completed ordinary control has binary severe safety recall 0.64069 and
272 dangerous false negatives among 757 severe buildings. The two previous
class-tempered resamplers did not improve those safety outcomes. Those
experiments do not establish that every form of resampling is ineffective.

The present hypothesis is that training on different, fixed bootstrap bags
while preserving observed class/source proportions can yield useful model
diversity without repeating the earlier change in class exposure. Individual
models may lose accuracy because each sees fewer distinct buildings. If an
ensemble is selected, its hypothesized benefit is more stable predictions;
better severe recall is not guaranteed. A matched ordinary ensemble is needed
to attribute a difference specifically to bootstrap, rather than to combining
multiple models or spending more computation.

## Selected sampling treatment

Reuse the same five strict leave-one-orthomosaic-out development folds and
3,242 frozen R160 buildings. Within each TRAIN fold:

1. Require one unique building group and one unique split group per row.
   Fail closed if a future dataset has several views in a protected group.
2. Form strata from `source_file × label`, using only TRAIN metadata.
3. Draw exactly the original number of rows in each stratum, with replacement.
   Each original row has equal probability within its stratum.
4. Draw the bag once per model. Keep its membership and multiplicities fixed
   across all 30 epochs; shuffle its order independently each epoch.
5. Keep N draws per epoch, batch 16, partial final batches and the original
   optimizer/gradient-accumulation budget. Do not rebalance classes or sources.

Protocol `Y8-UAV-STRATIFIED-BOOTSTRAP-v1` specifies sorted sample IDs,
lexicographically sorted source/label strata and Python `Random(seed).choices`.
Epoch ordering uses a separate generator seeded from the SHA256 of
`protocol_version|order|member_seed`. Neither generator changes the framework's
global training RNG. Proposed member seeds are 17, 29 and 43, paired with the
same ordinary training seeds when those controls are included. The prepared
15-bag bank is index-only evidence, not authorization for 15 trainings.

This exact implementation uses label ordering rather than the numeric-class
ordering of the earlier illustrative options simulation. The deterministic
bank below supersedes those illustrative indices. No seed/bag was selected
using predictive outcomes or its coverage statistic.

The original four-class loss, alpha-aware segmentation model, RGB/255,
original polygons, margin 0, R160 and zero augmentation remain unchanged.
The previously prepared `[1,1,2,2]` positive-loss candidate is parked, with its
PENDING scientific decision preserved; it is not combined with bootstrap.

## Preparation evidence

All 9,726 original RGB/label/validity assets, 3,242 saved target masks and the
five ordinary epoch-30 checkpoints passed hash checks. The 26 RFS execution
hashes and 39 nested preparation hashes still match. All five source/group
isolation checks pass; each building remains held out exactly once.

The real Ultralytics loader replayed 450 index epochs: **1,167,120
presentations and 73,170 batches**, with bit-exact ID order and unchanged
source/class counts. This is an index audit, not trained epochs. Across the
proposed 15 trainings the budget would be 20,016 optimizer updates; none was
executed. Model-free first-batch checks pass for all 15 configurations:
TRAIN follows the fixed bag, RGB/255 and alpha masks are preserved, and VAL
populations/order and normalized batches match the ordinary pipeline exactly.

The adapter inherits the original model factory and binds only the TRAIN
loader. Full image-stream and actual optimizer-hook evidence remains required
during any separately registered scientific execution. First-batch checks do
not establish an end-to-end model/validator execution result.

| Held-out fold | Unique TRAIN buildings in bags 17 / 29 / 43 | Unique across three bags |
|---|---:|---:|
| Kennedy Green | 63.98% / 62.33% / 63.58% | 95.25% |
| San Carlos | 63.98% / 63.64% / 63.26% | 94.67% |
| Ft Myers | 63.20% / 62.43% / 62.88% | 93.95% |
| Ida | 63.52% / 63.07% / 62.72% | 94.59% |
| Idalia | 63.31% / 62.86% / 63.01% | 94.57% |

Class counts are exact in every bag and epoch. Distinct-building coverage
ranges from 60.76–65.53% for major damage and 61.74–68.46% for destroyed.
These are membership statistics, not recall estimates. The largest observed
multiplicity is seven. The singleton Idalia destroyed stratum, when present
in TRAIN, appears exactly once per epoch in every bag; bootstrap cannot create
additional independent evidence for that rare stratum.

Visual evidence reuses the same 50 native R160 examples (45 earlier anchors
plus five additions). `muestras_bootstrap.html` displays untouched images with
their multiplicities in every proposed bag and explicit exclusion in their
held-out fold. Image hashes are unchanged. The earlier pixel/label review
remains the visual context; no new label judgments or predictive panels are
claimed. Full identities, images and schedules remain under ignored
`outputs/local_context/yolov8_uav_stratified_bootstrap/`.

**34 tests pass:** 17 new bootstrap/adapter tests, 12 frozen repeat-factor
sampler regressions and five alpha-validity tests. They cover fixed counts,
membership, RNG isolation, singleton strata, protected-unit rejection,
partial batches, ID remapping, epoch/retry limits, original TRAIN/VAL dispatch,
synthetic runtime traces and refusal to infer execution authorization or
resolve pending metrics from a preparation config. No scientific models are
used by these tests.

## Comparison options still requiring a scope selection

All timings extrapolate the existing five ordinary controls' total training
time of 267.53 minutes. Evaluation and new overhead are additional and have
not been measured.

| Scope | New bootstrap trainings | New ordinary trainings | Approximate training time | Claim boundary |
|---|---:|---:|---:|---|
| Individual pilot, seed 17 | 5 | 0 | 4.46 h | Tests individual bootstrap models, not ensemble benefit |
| Three bootstrap members per fold | 15 | 0 | 13.38 h | Ensemble versus existing individual controls confounds bootstrap and aggregation |
| Matched three-member ensembles | 15 | 10 | 22.29 h | Reuse the five exact seed-17 controls and add ordinary seeds 29/43 to separate bootstrap from aggregation |

The last option is the recommended comparison for the ensemble hypothesis.
It contains 30 trained members in total, five of which already exist, so
**25 new trainings** are proposed. A pilot's individual failure alone cannot
reject an untested ensemble hypothesis.

YOLO returns instances, masks and class scores, so aggregation needs an
explicit target-independent rule. The existing compact prediction caches
contain neither the masks nor full four-class score vectors. They cannot
support simple probability/mask averaging. If an ensemble is selected, its
predictor/association/aggregation implementation and synthetic native-parity
tests must be completed before registration. Fresh inference of existing
controls may be required; that scope is not authorized by this preparation.
No specific fusion algorithm has yet been selected or tested.

Never combine models from different folds: four of the five historical
controls trained on any given held-out source. All ensemble members must
share the same held-out fold. Do not use target masks, labels or correctness
to associate detections or select members/weights. Freeze any aggregation
rule before new scientific outcomes, not after comparing held-out results.

## Evaluation and next gate

Keep fixed epoch 30, operational confidence 0.50 and alpha-aware mask matching
at IoU 0.50. No best-checkpoint, threshold, seed or bag search. Report pooled
and per-source/per-event classification and segmentation metrics, per-class
precision/recall/F1, dangerous false negatives, confusion matrices and
calibration when viable. Keep individual-member and ensemble results separate.

The historical wording conflict remains unresolved: binary severe safety
recall versus exact major/destroyed recall, and pooled versus equal-source
macro F1. The proposed primary rule is binary severe safety recall with an
equal-source macro-F1 floor of -0.01 **absolute** (one percentage point).
This is a proposal, not an owner-confirmed rule. Existing supported-cell
safeguards remain in the config. No choice is inferred from silence or scores.

Next: Miguel selects the run scope and resolves those two metric definitions;
then finish the corresponding inference/orchestration implementation and
register the concrete runs for authorization. No execution launcher is ready
or authorized in this preparation block.

Repeated development on five known sources is not an independent estimate
of generalization to an unseen disaster. Source/class stratification preserves
the observed geography; it does not generate new disasters or independent
flights. Out-of-bag training exclusions are descriptive only and cannot replace
the strict source-held-out evaluation. Hurricane Laura remains sealed.

## Files and local boundaries

New implementation: `configs/yolov8_uav_stratified_bootstrap.json`,
`scripts/yolov8_uav_stratified_bootstrap.py`,
`scripts/yolov8_uav_bootstrap_trainer.py`,
`scripts/prepare_yolov8_uav_stratified_bootstrap.py` and
`tests/test_yolov8_uav_stratified_bootstrap.py`.
Scientific records: this document and `UAV_PREPROCESSING_EXPERIMENTS.md`.
Local continuity: execution plan, candidate workflow/state and advisor-context
note. No prior scientific implementation, input, model or completed decision
was replaced. No installation, external service, Git mutation or deployment
was performed.
