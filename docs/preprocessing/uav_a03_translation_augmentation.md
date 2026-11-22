# UAV-A03: train-only translation augmentation

## Current status

**`COMPLETE — REJECT translation augmentation; retain none`**

The geometry gate, selection rules, fixed data boundary, and stop conditions
below were recorded before the UAV-A03 audit. ±10% was rejected before model
training. ±2% and ±5% were trained with three paired seeds, but neither could
satisfy the full decision rule.

## Scientific question

UAV-P05 showed that the released building polygon can be displaced from the
manually aligned reference. The mean center shift was 32.78 source pixels,
5.75% of the building bounding-box diagonal, and the 95th percentile was
10.60%. The current 0% crop excluded more than 1% of corrected building area
for 157/207 fixed TRAIN-30% buildings.

UAV-A03 asks whether small random movement of the source crop during training
improves cross-orthomosaic damage classification without removing too much
building evidence or harming `major damage` and `destroyed` recognition.

This is different from the rejected UAV-P05 10% deterministic buffer. The
buffer permanently changed every input. UAV-A03 retains the frozen 0% input
at evaluation and exposes only training appearances to reproducible random
miscentering.

## Approved scope

Miguel approved the following protocol on 2026-08-03:

- use only the fixed TRAIN-30% subset;
- do not repeat TRAIN-10% or TRAIN-20%;
- audit ±2%, ±5%, and ±10% source-window translation before training;
- stop any geometrically unsafe candidate;
- use paired seeds 17, 29, and 43 for the screen;
- extend at most one finalist with seeds 59 and 71;
- defer the 90% and 80% random-crop variants to UAV-A04 because crop-and-
  resize also changes scale.

Deferral is not a performance-based rejection. It prevents a translation
experiment from duplicating or confounding the planned zoom experiment.

## Fixed data and model boundary

| Role | Buildings | Orthomosaics | Events |
|---|---:|---:|---|
| Fixed TRAIN-30% | 207 | 2 | Ian and Ida |
| Fixed development evaluation | 331 | 2 different orthomosaics | Ian and Ida |

The following remain unchanged:

- UAV-P01 alpha validity and black fill;
- UAV-P04 original 0% building bounding box;
- UAV-P05 original released polygon, without correction or buffer;
- UAV-P06 96×96 aspect-preserving padded-bilinear RGB input;
- no UAV-A01 flip or rotation augmentation;
- no UAV-A02 photometric augmentation;
- `SmallDamageCNN`, class-weighted cross-entropy, AdamW, 25 epochs, batch size
  16, no scheduler, and final-epoch evaluation;
- normalization `uint8 / 127.5 - 1.0`, pending UAV-P08.

The reused leakage boundary must have zero overlap in sample, building,
orthomosaic/flight/sequence surrogate, exact-duplicate group, and pHash≤6
perceptual-duplicate group. No internal-test row, official-Test source, or
reserved final event may be read.

## Translation definition

For a building crop with width `w` and height `h`, a candidate with maximum
fraction `f` samples two shared deterministic values in `[-1, 1]` and uses:

```text
dx = round(shared_x × f × w)
dy = round(shared_y × f × h)
```

The source window keeps the same width and height and moves by `(dx, dy)`.
Real neighboring source pixels enter from one side while evidence can leave
from the other. The result is then rendered with the frozen 96×96 pipeline.

The shared values depend only on experiment ID, seed, epoch, and sample ID.
The ±2%, ±5%, and ±10% variants therefore use the same direction and relative
magnitude before scaling. Model initialization and minibatch order use
separate deterministic streams.

Alpha-zero or source-out-of-bounds pixels are black. Valid dark RGB pixels
remain valid and are never treated as missing data.

## Geometry gate before training

For each intensity and every TRAIN-30% building, audit the eight maximum
directions: left, right, up, down, and the four corners.

A candidate is eligible for classifier training only if all checks pass:

1. at least 95% of all buildings retain at least 90% of their released
   polygon in their worst audited direction;
2. at least 90% of `major damage` buildings pass the same 90% retention rule;
3. at least 90% of `destroyed` buildings pass it;
4. no building retains less than 80%;
5. alpha-invalid pixels remain black.

The audit reports the complete retention distribution and the fractions that
lose more than 1%, 5%, 10%, and 20% of polygon area. Visual evidence uses the
same deterministic buildings across all variants and remains local because it
contains source imagery.

The released polygon is the only universally available geometry used by this
gate. The manually aligned UAV-P05 polygons remain a development reference,
not an assumed inference-time input.

## Classifier screen and stop rule

The primary metric is equal-event macro F1: calculate four-class macro F1 for
Ian and Ida separately, then average the two events with equal weight.

Report at least:

- macro F1 and weighted F1;
- balanced accuracy;
- per-class precision, recall, and F1;
- confusion matrices;
- multiclass Brier score and 10-bin ECE;
- ordinal mean absolute error;
- results by event;
- major-damage and destroyed recall;
- translation and polygon-retention diagnostics.

At the three-seed screen, a candidate is eligible for confirmation only if:

- its paired mean equal-event macro-F1 difference is positive;
- it wins at least two of three seeds;
- mean major-damage recall does not fall by more than 0.05;
- mean destroyed recall does not fall by more than 0.05;
- its geometry gate passed.

Rank eligible candidates by paired macro-F1 improvement and confirm only one.
If none qualifies, stop without seeds 59 and 71.

## Final decision rule

A five-seed finalist can be `KEEP` only if:

- the paired macro-F1 95% confidence interval is entirely positive;
- it beats no augmentation in both Ian and Ida;
- it wins all five paired seeds;
- neither severe-class recall drops by more than 0.05;
- it improves a common deterministic synthetic-offset stress comparison.

Historical baseline artifacts preserve predictions but not trained weights.
Therefore, baseline retraining for the stress comparison is conditional on a
finalist existing and is forbidden otherwise. This avoids redundant work.

## Geometry-audit result

The audit evaluated every TRAIN-30% polygon in all eight maximum cardinal and
corner directions. Values below use the worst direction for each building.

| Candidate | ≥90% retained | Major pass | Destroyed pass | Mean retention | Minimum retention | Gate |
|---|---:|---:|---:|---:|---:|---|
| ±2% | 207/207 (100.00%) | 38/38 (100.00%) | 20/20 (100.00%) | 99.41% | 96.10% | `PASS` |
| ±5% | 206/207 (99.52%) | 37/38 (97.37%) | 20/20 (100.00%) | 97.21% | 89.43% | `PASS` |
| ±10% | 151/207 (72.95%) | 28/38 (73.68%) | 11/20 (55.00%) | 91.34% | 79.08% | `REJECT BEFORE TRAINING` |

±10% failed every retention guardrail. It was especially unsafe for the
destroyed class, where nine of twenty buildings lost more than 10% of their
released polygon in the worst direction. No ±10% classifier run was made.

For ±2%, 33 buildings lost more than 1% of polygon area, but none lost more
than 5%. For ±5%, 206 buildings lost more than 1%, 37 lost more than 5%, and
one major-damage building lost more than 10%; no building lost more than 20%.
Alpha-invalid and padding pixels remained black in every audited rendering.

The local source-image comparison used the same eight deterministic buildings
for none, ±2%, ±5%, and ±10%. It remains under the ignored `outputs/` path and
must not be staged or published.

## Three-seed classifier screen

The baseline reused the exact historical no-augmentation runs only after
byte-level rendering and complete configuration equivalence passed. ±2% and
±5% each added three real training runs with seeds 17, 29, and 43.

| Variant | Equal-event macro F1 | Paired Δ [95% CI] | Seed wins | Balanced acc. | Major recall | Destroyed recall | Ordinal MAE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| None | 0.4004 ± 0.0325 | Reference | — | 0.4615 | 0.5381 | **0.3268** | 0.6784 |
| ±2% | 0.4015 ± 0.0067 | +0.0011 [−0.0726, +0.0748] | 1/3 | 0.4661 | 0.6063 | 0.3292 | 0.6730 |
| ±5% | **0.4076 ± 0.0217** | +0.0073 [−0.0198, +0.0343] | 2/3 | **0.4816** | **0.6333** | 0.2917 | **0.6598** |

±2% failed the screen because it beat the paired baseline in only one of
three seeds. Its raw mean gain was 0.0011 and its paired interval was wide and
crossed zero.

±5% passed the permissive three-seed promotion gate: its mean difference was
positive, it won two seeds, and both severe-recall drops stayed within the
five-point screen guardrails. It was the provisional screen leader, not a
`KEEP` result.

### Event result

| Variant | Ian macro F1 | Ida macro F1 |
|---|---:|---:|
| None | 0.4032 | **0.3975** |
| ±2% | **0.4322** | 0.3708 |
| ±5% | 0.4238 | 0.3915 |

Both translation ranges improved Ian but reduced Ida. The effect therefore
did not transfer consistently across the two development events.

### Per-class tradeoff

| Class | Metric | None | ±2% | ±5% |
|---|---|---:|---:|---:|
| No damage | F1 | 0.6257 | 0.6314 | **0.6324** |
| Minor damage | F1 | **0.2276** | 0.2002 | 0.2143 |
| Major damage | Recall | 0.5381 | 0.6063 | **0.6333** |
| Major damage | F1 | 0.3567 | 0.3725 | **0.3976** |
| Destroyed | Recall | **0.3268** | 0.3292 | 0.2917 |
| Destroyed | F1 | 0.3915 | **0.4019** | 0.3862 |

The ±5% variant shifted recognition toward `major damage`: major recall rose
by 9.52 points, while destroyed recall fell by 3.52 points. The destroyed
drop remained within the screen guardrail but did not support a safer final
pipeline.

## Preregistered staged stop

The final `KEEP` rule required a candidate to win all five paired seeds. The
±5% screen leader had already lost seed 29:

| Seed | None macro F1 | ±5% macro F1 | Winner |
|---:|---:|---:|---|
| 17 | 0.3639 | **0.3836** | ±5% |
| 29 | **0.4263** | 0.4257 | None |
| 43 | 0.4110 | **0.4136** | ±5% |

Seeds 59 and 71 cannot remove an existing paired loss. The all-five-seed rule
was therefore mathematically unreachable before the extension. The extension
and common-offset stress-baseline retraining were stopped as non-decisive.
This saved the two new finalist extension runs plus the model reruns that
would have been required only for the stress comparison.

The absent stress comparison is not evidence that translation lacks synthetic
offset robustness. It is unnecessary evidence for this pipeline decision
because the candidate had already failed an irreversible final requirement.

## Independent validation

Final validation independently recalculated 198 metric values from all 2,979
per-building predictions in nine payloads: three reused baseline payloads and
six new translation runs. The maximum absolute difference was 2.19×10⁻⁸ with
a 1×10⁻⁷ tolerance.

Probability normalization, predicted classes, paired initialization, fixed
counts, geometry gates, unaugmented primary evaluation, alpha-invalid black
fill, leakage controls, and the prohibited-data boundary all passed. No
internal-test row, official-Test source, or reserved final event was read.

## Final decision

**`REJECT` UAV-A03 translation augmentation and retain no train-only spatial
shift in the current UAV pipeline.**

±10% was geometrically unsafe. ±2% produced no stable gain. ±5% had the best
mean screen result but the improvement was small and uncertain, reversed by
event, lost one paired seed, reduced destroyed recall, and could not satisfy
the preregistered all-five-seed requirement. The crop-and-resize variants
remain deferred to UAV-A04 and are not rejected by this result.

**Subsequent status:** UAV-A04 completed the centered scale-changing crop
question and rejected centered zoom augmentation. It did not reintroduce an
independent random crop-position shift. The current pipeline therefore retains
neither source-window translation nor centered zoom.

## Limitations

- The approved protocol used TRAIN-30% only, so there is no TRAIN-10%/20%
  learning-curve evidence.
- Four orthomosaics from Ian and Ida test cross-orthomosaic development
  transfer, not the untouched final event.
- The geometry gate uses the released polygon rather than a perfect visible-
  building mask.
- `SmallDamageCNN` is a controlled augmentation probe, not the final model.
- The stopped stress test cannot support a separate claim about robustness to
  synthetic offsets; it was unnecessary for the already determined pipeline
  decision.

## Evidence

- `scripts/run_uav_a03_translation_augmentation_experiment.py`
- `tests/test_uav_a03_translation_augmentation_experiment.py`
- `reports/preprocessing/uav_a03_translation_augmentation/summary.json`
- `reports/preprocessing/uav_a03_translation_augmentation/final_validation.json`
- `reports/preprocessing/uav_a03_translation_augmentation/geometry_group_summary.csv`
- `reports/preprocessing/uav_a03_translation_augmentation/screen_variant_comparison.csv`
- `reports/preprocessing/uav_a03_translation_augmentation/screen_paired_differences.csv`
- `docs/assets/uav-preprocessing/UAV-A03_metric-comparison.png`
- `docs/assets/uav-preprocessing/UAV-A03_confusion-matrix.png`

No GeoTIFF, source crop collection, model weight, checkpoint, credential, or
reserved-event artifact will be added to version control.
