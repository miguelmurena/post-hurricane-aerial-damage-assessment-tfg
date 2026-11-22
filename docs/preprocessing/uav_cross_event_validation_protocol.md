# UAV cross-event preprocessing validation protocol

## Protocol status

**Registry ID:** `UAV-XE-01`  
**Status:** `PREREGISTERED — NEEDS FULL DATA`  
**Purpose:** select UAV preprocessing for transfer to a disaster event that
was not used for training.

The implementation and leakage checks are ready. The local development corpus
now contains Hurricane Ian, Hurricane Ida, and the explicitly approved
Hurricane Idalia sources. It can produce three leave-one-event-out diagnostic
folds, but it still cannot freeze preprocessing for unseen-event
generalization because Idalia contains only 2 eligible `destroyed` buildings,
below the minimum support needed to resolve the protocol's 0.05
minority-recall guardrail.

Hurricane Laura was declared and sealed as the final event on 2026-08-05. It
is absent from every current development manifest. Its source data and class
distribution remain sealed until phase 13.

Hurricane Michael is not the final event. Its approximately 26 GB of imagery
was excluded from the current scope and was not downloaded or inspected.

## Why this amendment is required

The latest controlled experiments used a valid cross-orthomosaic boundary:

| Role | Buildings | Orthomosaics | Events |
|---|---:|---:|---|
| TRAIN-30% | 207 | 2 | Ian and Ida |
| Development evaluation | 331 | 2 different orthomosaics | Ian and Ida |

The audit found zero prohibited overlap in sample, building, orthomosaic,
flight/sequence surrogate, exact-duplicate, and perceptual-duplicate groups.
Those experiments therefore remain valid measurements of transfer between
the four inspected orthomosaics.

However, both training and evaluation contain the same two disaster events.
That boundary does not directly estimate performance on an unseen disaster.
It can favor the unchanged baseline when an augmentation trades a small
within-event loss for robustness to a genuinely new event.

This is an external-validity limitation, not evidence that the existing
leakage audit failed.

## Current evidence that must remain unchanged

The historical experiment artifacts and decisions are not rewritten:

- `UAV-A02` brightness plus contrast improved five-seed mean macro F1 by
  0.0272 but reduced destroyed-damage recall by 0.0887;
- `UAV-A03` translation ±5% improved three-seed mean macro F1 by 0.0073 but
  reversed direction between Ian and Ida;
- `UAV-A04` centered zoom ±5% improved three-seed mean macro F1 by 0.0067 but
  also reversed direction between events;
- unsafe continuous rotations, ±10% translation, and ±10%/±20% zoom remain
  rejected on geometric evidence and will not be reopened;
- larger UAV-P06 inputs and exact UAV-A01 symmetries are not prioritized for
  cross-event confirmation because their current evidence was negative.

The current pipeline continues to use no A02/A03/A04 augmentation until new
evidence satisfies this protocol. A new confirmation may supersede a prior
decision; it may not silently reinterpret the old run.

## Required data boundary

### Development events

Use at least three independent disaster events for preprocessing selection.
Each event must contain at least 20 eligible examples in every damage class.
This threshold is tied to the 0.05 minority-recall guardrail: with fewer than
20 examples, one additional error changes recall by more than 0.05. More than
one orthomosaic or flight per event is preferred so event effects can be
separated from source-image effects.

All development rows must be grouped by:

- disaster event;
- building identity;
- orthomosaic or source image;
- flight and sequence;
- temporally adjacent frames where applicable;
- exact duplicate group;
- perceptual near-duplicate group;
- equivalent geographic or source group.

If any required group crosses events, the protocol is `BLOCKED` until that
identity conflict is resolved.

### Reserved final event

Hurricane Laura is the separate reserved disaster event. Keep its imagery,
annotations, class distribution, metrics, and source examples sealed. It must
not enter:

- preprocessing or augmentation selection;
- architecture or hyperparameter selection;
- normalization-statistic estimation;
- threshold selection;
- early stopping;
- failure-case analysis.

The final event is evaluated once only after the complete pipeline is frozen.
The publisher stores Laura in its `Train` partition, so this is a custom
project-level event holdout and not the publisher's untouched official `Test`
split.

The phase-3 availability check used the pinned official catalogue and
confirmed two sUAS sources with paired building-damage annotation paths. No
source file was opened or downloaded. The public dataset card did
automatically show its aggregate event summary and one annotation-schema
example after Laura had already been selected provisionally. The holdout is
therefore event- and source-data-blind for modelling, but not perfectly
metadata-blind. This exposure is fixed in the machine-readable seal rather
than being hidden.

## Leave-one-development-event-out design

For each development event in turn:

1. assign the complete held-out event to development evaluation;
2. assign every other development event to training;
3. verify zero overlap across every mandatory grouping field;
4. calculate all training statistics from that fold's training events only;
5. apply random augmentation only to the training role;
6. leave evaluation imagery clean and deterministic;
7. train the paired baseline and candidate from identical initialization and
   sample order;
8. report the held-out event separately before aggregating folds.

Deterministic preprocessing must be applied identically to training and
evaluation. Train-only augmentation must never be copied into evaluation to
make the two distributions look artificially similar.

For any future model that uses early stopping, create an inner grouped
validation boundary entirely inside the training events. The outer held-out
event must not select the stopping epoch.

## Confirmation queue

Only the three ambiguous, geometrically safe candidates are reopened:

| Confirmation ID | Candidate | Frozen candidate |
|---|---|---|
| `UAV-A02-XE-01` | Photometric robustness | brightness 0.9–1.1 plus contrast 0.9–1.1 |
| `UAV-A03-XE-01` | Alignment robustness | source-window translation ±5% |
| `UAV-A04-XE-01` | Scale robustness | centered zoom 0.95–1.05 |

Compare each candidate separately with the unchanged pipeline. Do not combine
them until an individual candidate passes. Reuse a shared paired baseline for
the same fold, subset, and seed.

## Training schedule

### Development screen

- construct grouped, stratified 10%, 20%, and 30% training subsets inside
  every outer fold;
- use seeds 17, 29, and 43;
- keep the same reference model and optimization settings across candidates;
- report learning-curve direction across subset sizes;
- promote at most one candidate after considering all held-out events.

### Full-development confirmation

- use all eligible training rows in every outer fold;
- use paired seeds 17, 29, 43, 59, and 71;
- confirm the screened candidate with the reference probe;
- confirm any retained deterministic size or normalization choice with at
  least one realistic pretrained architecture before freezing the final
  model pipeline.

## Metrics and uncertainty

The primary metric is the equal-weight mean of four-class macro F1 across
held-out development events. Also report:

- weighted F1 and balanced accuracy;
- per-class precision, recall, and F1;
- confusion matrices for every event;
- major-damage and destroyed-damage recall;
- ordinal MAE;
- Brier score and calibration when viable;
- results by orthomosaic or flight inside each event;
- training and inference cost when materially changed.

Uncertainty must preserve the paired fold-and-seed structure. Treat the
disaster event as the highest-level independent unit. Do not treat hundreds
of buildings from the same event as hundreds of independent demonstrations
of cross-event generalization.

## Decision rules

The all-five-seed-wins rule is retired for new cross-event confirmations. It
is replaced prospectively, without changing historical decisions.

### `KEEP`

All conditions must pass:

- full-confirmation mean paired macro-F1 improvement is at least 0.01;
- the paired 95% uncertainty interval is above zero;
- no held-out event loses more than 0.02 macro F1 on average;
- mean major-damage recall does not fall by more than 0.05;
- mean destroyed-damage recall does not fall by more than 0.05;
- all geometric and validity checks pass;
- the result is not driven by only one orthomosaic or seed.

### `REJECT`

Use `REJECT` when a candidate is geometrically unsafe, reliably harmful, or
its uncertainty excludes the minimum 0.01 practical improvement.

### `NEEDS FULL DATA`

Use `NEEDS FULL DATA` when the mean is promising but uncertainty, event
coverage, class coverage, or source diversity cannot distinguish a useful
effect from noise. An inconclusive result must not be forced into `REJECT`.

## Current expanded diagnostic — 2026-08-04

Miguel explicitly approved the two Hurricane Idalia UAS orthomosaics as
development data. Although the publisher stores Idalia under its official
`Test` directory, this project treats it as part of a custom development
protocol. Consequently, results must not be described as performance on the
publisher's untouched official test split, and every compared model must use
the same custom boundary.

Only these Idalia files were downloaded: two GeoTIFFs and their two building
damage annotation files, totaling approximately 1.21 GB. Raw data remains
outside the repository.

| Event | Buildings | No damage | Minor | Major | Destroyed | Orthomosaics |
|---|---:|---:|---:|---:|---:|---:|
| Hurricane Ian | 402 | 177 | 127 | 37 | 61 | 2 |
| Hurricane Ida | 136 | 25 | 36 | 51 | 24 | 2 |
| Hurricane Idalia | 718 | 640 | 49 | 27 | 2 | 2 |
| **Combined** | **1,256** | **842** | **212** | **115** | **87** | **6** |

The expanded manifest audit found:

- 1,256 unique samples and zero building IDs shared across events;
- zero alpha-invalid rejections under UAV-P01's strict `> 0.50` rule;
- 53 `un-classified` and 7 `obscured` Idalia annotations excluded from the
  four-class task;
- 31 annotation/view IDs reused between the two Idalia orthomosaics, but zero
  reused building IDs; source-scoped deterministic sample IDs prevent false
  key collisions while preserving the original identifiers;
- five pHash≤6 candidate pairs in the combined pool, including two
  cross-event candidates at distance 6; visual review confirmed that both
  cross-event candidates show different roofs and are false positives;
- zero confirmed exact or perceptual duplicate groups crossing events; and
- zero unreviewed cross-event pHash candidates.

The three materialized folds are:

| Held-out event | Training buildings | Evaluation buildings | Permitted use |
|---|---:|---:|---|
| Hurricane Ian | 854 from Ida + Idalia | 402 | Diagnostic only |
| Hurricane Ida | 1,120 from Ian + Idalia | 136 | Diagnostic only |
| Hurricane Idalia | 538 from Ian + Ida | 718 | Diagnostic only |

All evaluation rows have augmentation disabled. The current audit status is
`NEEDS FULL DATA`, not `BLOCKED`: group isolation and the final-event seal
pass, but Idalia's `destroyed` support is insufficient. These folds may expose
event reversals and help debug the implementation; they must not yet produce
a `KEEP` decision.

## Historical two-event diagnostic

The existing 538-row manifest can be rotated in two directions:

| Held-out event | Training buildings | Evaluation buildings | Permitted use |
|---|---:|---:|---|
| Hurricane Ian | 136 from Ida | 402 from Ian | Diagnostic only |
| Hurricane Ida | 402 from Ian | 136 from Ida | Diagnostic only |

This historical diagnostic can expose a strong event reversal, but it cannot
select or freeze preprocessing because each fold trains on only one event and
event is still confounded with a very small number of orthomosaics. It has now
been superseded for diagnostic work by the three-event manifest above.

## Implementation

Build the source-scoped expanded manifest and review pHash candidates with:

```bash
python scripts/expand_uav_cross_event_manifest.py \
  --data-root /path/to/crasar_uas_preprocessing_dev_v1 \
  --base-manifest reports/preprocessing/uav_p04_tiebreak/uav_p04_tiebreak_manifest.csv \
  --output-dir outputs/local_context/uav_cross_event_idalia \
  --phash-review /path/to/phash_manual_review.csv
```

Then materialize the current diagnostic folds with:

```bash
python scripts/build_uav_cross_event_folds.py \
  --input-manifest outputs/local_context/uav_cross_event_idalia/expanded_development_manifest.csv \
  --output-dir outputs/local_context/uav_cross_event_idalia/folds \
  --development-event-override "Hurricane Idalia" \
  --write-fold-manifests
```

The validator reads manifest metadata only. It writes a summary audit and,
when requested, one manifest per fold with explicit `train` or `evaluation`
roles and an `augmentation_allowed` safeguard. `--require-ready` is
intentionally omitted while minority support is unresolved. A future `READY`
result requires at least three development events,
at least 20 evaluation examples per event/class cell, a declared but absent
final event, unique sample IDs, completed cross-event pHash review, and zero
grouping conflicts.

## Consequences of this correction

- existing cross-orthomosaic results remain reproducible and correctly
  scoped;
- A02, A03, and A04 remain excluded provisionally rather than being treated
  as universally disproven;
- additional minority-class development data are required before
  preprocessing can be frozen for unseen-event generalization;
- Hurricane Laura can remain scientifically valid only while its source data,
  distribution, and metrics stay sealed until the pipeline is frozen.
