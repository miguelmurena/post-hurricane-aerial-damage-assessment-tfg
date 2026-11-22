# Controlled repeat-factor sampling: seed-17 preparation

Date: 2026-09-07. Candidate: `Y8-UAV-ORTHO-RFS-S17`.
Preparation: `Y8-UAV-ORTHO-RFS-S17-PREP-v1`.

Status: **preparation passed with runtime limitations; scientific decision
`PENDING`**. Miguel authorized preparing the proposed alternative after reviewing
the rejected replacement-sampling result. No scientific or timing run, model
load, new inference, final-event access or external action is authorized or
performed by this preparation.

## Dataset-specific hypothesis

The rejected class-only replacement sampler increased severe-class exposure
but produced 75 additional dangerous false negatives. Its saved schedule audit
contained only 61.1–62.3% distinct TRAIN buildings per N-presentation epoch.
The error review did not establish that this limited variety caused the loss.

This candidate tests whether more uniform repetition and guaranteed coverage
within complete sampling cycles help while retaining the previous target class
exposure. It changes the sampling schedule, not RGB, masks, labels, model,
loss weights, source weighting, augmentation or the training budget. It is not
a hard-example sampler and does not select buildings from validation errors.

The exact previous candidate remains `REJECT_AT_SEED17_GUARDRAIL_FAILURE`.
No predicted benefit of the new candidate is recorded as an observed result.

## Exact proposed sampler

For TRAIN class count `n_c`, let `n_max = max(n_c)`. Each building of class c has
repeat factor:

```text
r_c = sqrt(n_max / n_c)
```

This is the repeat-factor formulation `max(1, sqrt(t/f_c))` with
`t = max(TRAIN class frequency)`. The threshold is derived entirely from the
training fold to preserve the old target proportions; it is not an optimized
threshold or a borrowed numerical LVIS default. The original mechanism is
documented in the [Detectron2 sampler implementation](https://detectron2.readthedocs.io/en/latest/_modules/detectron2/data/samplers/distributed_sampler.html#RepeatFactorTrainingSampler).
This local proposal does not require installing Detectron2.

Within each complete repeat cycle:

1. Visit TRAIN identities in sorted sample-ID order to assign repeat counts.
2. Give each identity `floor(r_c)` copies and one additional copy with
   probability `r_c - floor(r_c)`.
3. Uniformly shuffle the complete repeated list using a persistent
   `random.Random(17)` stream.
4. Consume that list before constructing the next cycle.

All repeat factors are >=1. Every complete cycle therefore contains every
TRAIN building. The current five folds need at most three copies of an
individual building per cycle (two in Idalia); this bound follows from their
counts, not a separately tuned cap. No image is synthesized or transformed.

The long-run target presentation share of class c is:

```text
n_c * r_c / sum(n_j * r_j) = sqrt(n_c) / sum(sqrt(n_j))
```

This exactly matches the previous `1/sqrt(n_c)` weighted replacement sampler.
Finite realized counts, repetition variance and ordering differ. Consequently,
this is a controlled comparison of the schedule as a whole, not proof that
coverage alone causes any future accuracy change.

## Equal-budget epochs versus full repeat cycles

A complete repeat cycle is expected to be 1.194–1.364 times the number of
TRAIN buildings. Giving it the same "epoch" label as the ordinary baseline
and running 30 such cycles would increase training work and confound the test.

The proposed loader instead returns exactly N presentations per trainer epoch,
for 30 epochs. Unfinished repeat cycles carry across epoch boundaries. Only the
last cycle is truncated, at the exact final budget. Nothing is padded or dropped
at an epoch boundary. Partial batches match the ordinary control.

Thus each full repeat cycle has 100% coverage, while a fixed-cost N-draw epoch
does not. Both quantities are reported, with different denominators.

| Held-out source | TRAIN N | Expected full cycle size | Previous distinct/N epoch | Proposed distinct/N epoch | Complete cycles consumed |
|---|---:|---:|---:|---:|---:|
| Kennedy Green | 2,254 | 3,074.4 | 61.50% | 74.50% | 21 |
| San Carlos | 2,665 | 3,538.7 | 61.87% | 75.13% | 22 |
| Ft Myers | 2,481 | 3,206.6 | 61.29% | 75.22% | 23 |
| Ida | 2,900 | 3,874.9 | 61.14% | 74.63% | 22 |
| Idalia | 2,668 | 3,185.9 | 62.30% | 77.55% | 25 |

Previous figures come from the saved deterministic replacement-schedule audit,
not an observed per-batch training trace. Proposed figures come from the exact
prepared schedule, replayed through the real index-only loader. Ordinary
without-replacement sampling covers 100% of TRAIN in each N-draw epoch.

Every training building appears at least 21–25 times over the proposed budget,
depending on the fold. This is fewer guaranteed ordinary visits than the
baseline's 30; extra presentations go to the less frequent classes. The final
partial cycle is explicitly included in the audit and does not claim complete
coverage. No assertion about previous cumulative coverage or memorization is
made from per-epoch figures.

## Minority-class and source effects

The maximum absolute discrepancy between any realized class share and its
target is 0.1613 percentage points. The schedule passes a fixed technical
tolerance of one percentage point; no retries, seed search or parameter sweep
were used to pass it. Target shares match the old sampler within 1e-12.

| Source | Target major share | Realized major share | Target destroyed share | Realized destroyed share |
|---|---:|---:|---:|---:|
| Kennedy Green | 17.961% | 17.955% | 18.265% | 18.255% |
| San Carlos | 19.982% | 20.050% | 15.801% | 15.847% |
| Ft Myers | 21.490% | 21.498% | 12.971% | 12.929% |
| Ida | 18.308% | 18.313% | 14.905% | 14.895% |
| Idalia | 20.819% | 20.810% | 17.154% | 17.108% |

The full per-class audit also contains per-building presentation minima/maxima,
unique fraction per fixed-cost epoch, and source/class presentation counts.
Source has no weight of its own: within a class, buildings have equal expected
repeats. A source with more examples of a class still contributes more of that
class; this proposal does not claim to solve domain imbalance.

The five validation sources contain 3,242 distinct buildings, each held out
exactly once, including 757 severe buildings. Three sources are from Ian, and
Idalia contains only one destroyed validation example. These limitations remain.

## Planned computation and comparison

All training settings remain the exact reference configuration: R160, CPU,
batch 16, workers 0, seed 17, 30 fixed-budget epochs, no early stopping, native
RGB/255, original alpha-validity loss, zero augmentation and original pretrained
initialization independently in each fold. No rejected checkpoint is resumed.

| Source | Total presentations | Total batches | Last batch size | Planned optimizer updates |
|---|---:|---:|---:|---:|
| Kennedy Green | 67,620 | 4,230 | 14 | 1,157 |
| San Carlos | 79,950 | 5,010 | 9 | 1,371 |
| Ft Myers | 74,430 | 4,680 | 1 | 1,280 |
| Ida | 87,000 | 5,460 | 4 | 1,493 |
| Idalia | 80,040 | 5,010 | 12 | 1,371 |
| Total | 389,040 | 24,390 | — | 6,672 |

Update counts reproduce the pinned trainer's gradient-accumulation/warmup
schedule and are cross-checked against its NumPy interpolation expression.
They are planned counts, not model updates executed by this preparation.
Keeping loader length, underlying population and epoch boundaries unchanged
also retains optimizer-auto inputs, learning-rate schedule and checkpoint/
validation frequency. Equivalent wall time or floating-point trajectories are
not guaranteed by equal operation counts.

The primary comparison proposes reusing the five completed fresh ordinary
seed-17 controls, conditional on exact input/configuration equivalence and
final runtime integration checks. The rejected resampling is a secondary
mechanism reference. Five new candidate runs are proposed; zero are authorized
here. No automatic new controls or other seeds are proposed if reuse fails:
that would require revising the plan and obtaining separate authorization.

Historical five-run wall totals are 267.53 minutes for ordinary controls and
268.10 minutes for the previous sampler. Approximately 4.5 hours is therefore
a planning estimate for five new candidates, plus fixed evaluation and any
new sampler overhead. It is not a measured new timing or uncertainty interval.

## Evaluation and unresolved owner decisions

Evaluation remains fixed at budget epoch 30, confidence 0.50 and alpha-aware
mask IoU 0.50. No checkpoint or confidence optimization is introduced. Report
all required classification, segmentation, calibration-when-viable, per-source,
per-event and modality metrics; safety and exact-class recalls stay distinct.

The following two choices have been explicitly asked of Miguel and remain
unanswered at preparation time:

- Primary success criterion: binary severe safety recall or mean exact
  major/destroyed recalls. Recommendation: binary severe safety recall, retaining
  separate exact-class safeguards.
- Macro-F1 floor: pooled or equal-orthomosaic mean. Recommendation:
  equal-orthomosaic mean, retaining the -0.01 absolute floor.

The existing source/class recall safeguard (support >=20, drop no worse than
-0.05), no increase in dangerous false negatives, and provisional single-seed
interpretation remain proposed. The two disputed fields are null in the new
configuration until Miguel resolves them. Historical reports and their original
decisions are not rewritten by the recommendations.

## Validation, visual evidence and limits

- All 12 new tests pass: coverage, repeat bounds, unchanged target exposure,
  deterministic replay, cycle carryover, final-budget truncation, partial batches,
  dataset-index remapping, early-reset rejection, exhausted-budget rejection,
  split/final-event protection and preparation-only configuration validation.
- The real pinned `InfiniteDataLoader` replayed 150 data epochs across the five
  folds, exactly matching the prepared identity stream and all batch sizes. Its
  dataset deliberately reverses index order to test identity remapping. It reads
  no images and creates no model.
- The split audit again confirms no source/building/group overlap, one held-out
  appearance per building/source and unaugmented validation. Sampling uses only
  TRAIN class counts. Final-event source reads remain zero.
- The same 45 representative R160 inputs from the preceding error review retain
  their exact file hashes. Existing contact sheets are reused as input evidence;
  there are no candidate predictions or output-mask comparisons yet. Sampling
  changes presentation order/count, so before/after RGB is identical.
- The local coverage plot was visually checked. It compares equal N-draw blocks;
  it does not present longer-cycle coverage as if it had the same cost.
- A model-trainer dispatch is not added to the historical shared trainer in this
  preparation. Connecting the audited sampler to the actual training entry point
  and checking its runtime batch/optimizer trace remain required before claiming
  full training integration. No model-based smoke test or timing was performed.

The preparation is complete as a sampler/proposal audit, not an executable
scientific run. Predictive superiority and causal explanations remain `PENDING`.

## Files and reproducibility

Non-ignored files created/updated for this preparation:

- `configs/yolov8_uav_orthomosaic_repeat_factor_seed17.json`
- `scripts/yolov8_uav_repeat_factor_sampling.py`
- `scripts/prepare_yolov8_uav_repeat_factor_seed17.py`
- `tests/test_yolov8_uav_repeat_factor_sampling.py`
- This document and the preparation entry in `UAV_PREPROCESSING_EXPERIMENTS.md`.

Local compressed schedules, identity mappings, audit, Spanish proposal and figure
are under ignored `outputs/local_context/yolov8_uav_repeat_factor_seed17/`.
The local execution plan, workflow and candidate-state JSON record the current
preparation scope and pending decisions. Private advisor context is not copied.

```sh
.venv/bin/python -m unittest discover -s tests -p 'test_yolov8_uav_repeat_factor_sampling.py'
MPLCONFIGDIR=/private/tmp/uav-rfs-mpl .venv/bin/python -m scripts.prepare_yolov8_uav_repeat_factor_seed17
```

These commands perform tests and preparation only. No datasets, imagery,
checkpoints, credentials or large binary outputs are added outside ignored
outputs. Existing local changes are preserved. No Git-state change, remote
communication, dependency installation or deployment was performed.
