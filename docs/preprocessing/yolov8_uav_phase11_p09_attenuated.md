# YOLOv8 UAV phase-11 P09 attenuated exterior

## Current result

**Candidate:** `Y8-UAV-P09-ATTENUATED`

**Protocol:** `Y8-UAV-P09-ATTENUATED-B00-96-v2`

**Status:** `CLOSED — REJECT ATTENUATION, RETAIN B00`

**Formal result:** `NEEDS FULL DATA — INCONCLUSIVE`

**Operational pipeline decision:** `REJECT`

**Execution so far:** exactly one temporary timing epoch and one authorized
30-epoch scientific run with seed 17

Miguel first authorized preparation and the no-training audit, then separately
authorized exactly one temporary timing epoch on 2026-08-17. He later
authorized exactly one 30-epoch scientific run with seed 17 against
`Y8-UAV-B00`. Both one-use authorizations are consumed. Another seed, a
repetition, another candidate, and access to the reserved Hurricane Laura
event remain unauthorized.

Miguel closed the candidate on 2026-08-18 after reviewing both recall and
precision. The formal one-seed result remains unchanged, attenuation is not
included in the pipeline, B00 is retained, and no later P09-attenuated seed is
authorized.

## Timing-only result

The one-use timing authorization was consumed successfully:

| Check | Result |
|---|---:|
| Complete timing epochs | 1 |
| Seed | 17 |
| TRAIN / VALIDATION | 2,270 / 972 |
| Epoch time including validation and checkpoint | 103.723 s |
| Observed total wall time | 148.463 s |
| Linear 30-epoch projection | 51.8615 min |
| Registered time band | `WITHIN_TARGET` |
| Candidate metrics extracted or interpreted | no |
| Scientific epochs | 0 |
| Other seeds or candidates | 0 |
| Laura references / source reads | 0 / 0 |

Ultralytics necessarily generated its normal internal validation output, but
the timing path did not extract, compare, interpret, or use those values. Only
duration, epoch count, population, transform registration, checkpoint count,
and safety checks entered the sanitized timing report.

## Scientific seed-17 authorization and preflight

Miguel separately authorized exactly one scientific run of 30 epochs with
seed 17 on the same frozen 2,270 TRAIN / 972 VALIDATION population, using
`Y8-UAV-B00` as the control. Scientific metrics may be calculated, viewed and
evaluated. The authorization excludes another seed, a repetition, another
candidate and Hurricane Laura.

The fail-closed preflight passed on 2026-08-17:

- 3,242 exact development cases and the 2,270/972 roles confirmed;
- exact-label P09 v2 profile and all input hashes confirmed;
- 30 epochs, seed 17, 96 px, batch 16, CPU, AMP off and random augmentation
  zero confirmed;
- timing report and its 51.8615-minute projection confirmed;
- model not loaded and epochs started: 0;
- Hurricane Laura references and source reads: 0/0;
- another seed, repetition and another candidate remain fail-closed.

The runner consumed the authorization immediately before preparing scientific
outputs and loading the model. Its 30 epochs and all registered evaluations
completed. The reporting failure and recovery are documented below; the run
was not repeated.

## Scientific seed-17 result

The controlled comparison selected epoch 23 and confidence threshold 0.65.
All 30 checkpoints and all 570 checkpoint/threshold pairs were evaluated.
Every scientific, population, leakage, and final-event check passed.

| Metric | P09 attenuated | B00 seed 17 | P09 minus B00 |
|---|---:|---:|---:|
| Equal-source macro F1 | 0.51667 | 0.50408 | +0.01259 |
| Pooled macro F1 | 0.62743 | 0.62635 | +0.00108 |
| Weighted F1 | 0.64207 | 0.64523 | -0.00316 |
| Balanced accuracy | 0.63199 | 0.63126 | +0.00073 |
| Major-damage recall | 0.39130 | 0.48551 | -0.09420 |
| Destroyed recall | 0.85556 | 0.76667 | +0.08889 |
| Combined severe recall | 0.64035 | 0.66228 | -0.02193 |
| Dangerous false negatives | 82 | 77 | +5 |
| Building coverage | 0.97119 | 0.96811 | +0.00309 |
| Dice | 0.93522 | 0.89882 | +0.03640 |
| Foreground mean IoU | 0.90257 | 0.84267 | +0.05990 |
| Ignore-aware mask mAP50-95 | 0.54920 | 0.38051 | +0.16869 |

Precision, recall, and F1 were all measured for every damage class:

| Class | Precision B00 | Precision P09 | Delta | Recall B00 | Recall P09 | Delta | F1 B00 | F1 P09 | Delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| No damage | 0.75055 | 0.76267 | +0.01213 | 0.75385 | 0.72747 | -0.02637 | 0.75219 | 0.74466 | -0.00754 |
| Minor damage | 0.52448 | 0.50314 | -0.02133 | 0.51903 | 0.55363 | +0.03460 | 0.52174 | 0.52718 | +0.00544 |
| Major damage | 0.48551 | 0.52427 | +0.03876 | 0.48551 | 0.39130 | -0.09420 | 0.48551 | 0.44813 | -0.03737 |
| Destroyed | 0.72632 | 0.73333 | +0.00702 | 0.76667 | 0.85556 | +0.08889 | 0.74595 | 0.78974 | +0.04380 |

For major damage, attenuation therefore improves precision while sharply
reducing recall: its positive predictions are somewhat more reliable, but it
misses many more real major-damage buildings. The resulting major-damage F1
falls, and the total dangerous false-negative count rises.

The equal-source macro-F1 gain is inside the registered B00 seed-variability
boundary of +/-0.01943, and pooled macro F1 is nearly unchanged. Three of five
sources are nonnegative: San Carlos, Ida, and Idalia. Kennedy Green falls
-0.04340 and Ft Myers -0.00301. By class, destroyed F1 rises +0.04380 but major
damage F1 falls -0.03737.

The formal one-seed decision is `NEEDS FULL DATA — INCONCLUSIVE`. It does not
pass the strong-improvement rule because the primary gain is below the frozen
boundary and major-damage recall breaches the five-point safety guardrail. It
does not satisfy the formal large-deterioration rejection rule either, because
the primary metric is not materially negative and destroyed recall improves.
`KEEP` is prohibited with one seed.

The operational decision is to retain B00 and exclude this
attenuation from the current pipeline: the sizeable segmentation improvement
and higher destroyed recall are real signals, but they do not compensate for
an almost null aggregate classification gain, a 9.42-point loss in
major-damage recall, and five additional dangerous false negatives. Miguel
explicitly accepted this `REJECT` closure on 2026-08-18.

## Reporting failure and recovery

After training and evaluation had completed, the first reporting attempt
raised `TypeError: 'NoneType' object is not subscriptable`. The cause was a
missing `return` in the reporting helper that assembled candidate metrics; it
was an implementation defect in the runner, not a model, data, training, or
evaluation failure.

The failure report was preserved. A recovery-only path verified the complete
30-epoch training, 30 checkpoints, 570 existing evaluations, hashes, and all
scientific checks before writing the missing comparison. Recovery loaded no
model, ran zero epochs, and repeated no checkpoint inference. This did not
consume or imply a new scientific authorization.

## Dataset-specific hypothesis

The unchanged exterior can contain source-specific background cues, while a
black exterior can remove debris, flooding, vegetation, and neighboring-damage
context that may be useful for distinguishing severe damage. This candidate
tests a middle treatment: reduce the strength of the valid exterior by half
while preserving the building exactly.

The treatment could help if it makes the model attend more to the building
without discarding contextual evidence. It could hurt if severe classes rely
on that context, or if the polygon boundary becomes a shortcut. The completed
comparison found mixed evidence and did not establish a classification
benefit.

## Frozen definition

The v2 transform starts from the exact frozen B00 96x96 uint8 image and its
hash-frozen YOLO label. It:

- multiplies alpha-valid RGB pixels outside the released building polygon by
  `0.50`, with deterministic uint8 rounding;
- leaves all RGB pixels inside the building polygon bit-exact;
- keeps alpha-invalid pixels black;
- applies the same deterministic definition in TRAIN and VALIDATION;
- leaves geometry, labels, groups, population, split, margin, input size, and
  augmentation unchanged.

The fixed control is `Y8-UAV-B00`: original polygon, zero added margin, 96 px,
RGB/255, UAV-P01 validity, and zero augmentation.

## Corrected boundary implementation

The earlier shared P09 implementation used the polygon representation returned
by the Ultralytics loader. Ultralytics resampled that polygon to 1,000 float32
points before the image treatment. A focused real-loader diagnostic showed
that this representation did not reproduce the frozen YOLO label boundary:

| Role | Audited cases | Legacy mismatching cases | Mismatching pixels |
|---|---:|---:|---:|
| TRAIN | 20 | 20 | 2,537 |
| VALIDATION | 20 | 19 | 2,395 |

V2 reads the exact hash-frozen YOLO label instead. The candidate output now
matches the direct exact-label transform in every audited loader case and no
intended building pixel changes. The attenuation factor, hypothesis, roles,
and scientific comparison have not changed; this is an implementation
correction that isolates the intended treatment.

## Complete no-training audit

The static audit covered all 3,242 frozen development buildings: 2,270 TRAIN
and 972 VALIDATION, five sources, four classes, and all 20 validation
source/class cells.

| Group | Audited | Changed by attenuation |
|---|---:|---:|
| All buildings | 3,242 | 3,173 |
| TRAIN | 2,270 | 2,221 |
| VALIDATION | 972 | 952 |
| Destroyed | 297 | 293 |
| Major damage | 460 | 448 |
| Minor damage | 965 | 944 |
| No damage | 1,520 | 1,488 |
| Severe classes combined | 757 | 741 |

The median alpha-valid exterior occupied 25.19% of the 96x96 canvas. Its
median output/input luminance ratio was 0.50000, as required, and the median
absolute RGB change in that exterior was 55.13/255. Sixty-nine crops did not
change because they contained no nonzero alpha-valid exterior pixel to
attenuate. This is expected and does not remove them from the fixed population.

All identity, role, grouping, leakage, source/class coverage, file-hash,
determinism, exact-label, alpha, and minority-class gates passed. Building RGB
maximum absolute difference was zero and there were zero nonblack invalid
pixels.

## Real YOLO-loader audit

The actual training data path was exercised on the same 20 representative
TRAIN cases used by the shared visual evidence and on a deterministic set of
20 VALIDATION cases covering every source/class cell. All 40 candidate images
matched the direct exact-label transform. Bboxes, masks, classes, batch
indices, and validity masks remained bit-exact to B00.

No model was loaded, no candidate dataset was rebuilt, no epoch or candidate
metric was produced, and the separate M10-R160 job was not touched. Hurricane
Laura had zero references and zero source reads.

## Evidence

- Static report:
  `reports/yolov8_uav/Y8-UAV-P09-ATTENUATED/no_training_audit.json`
- Real-loader report:
  `reports/yolov8_uav/Y8-UAV-P09-ATTENUATED/loader_integration_audit.json`
- Timing-only report:
  `reports/yolov8_uav/Y8-UAV-P09-ATTENUATED/timing_epoch.json`
- Scientific summary:
  `reports/yolov8_uav/Y8-UAV-P09-ATTENUATED/summary.json`
- Comparison with B00 seed 17:
  `reports/yolov8_uav/Y8-UAV-P09-ATTENUATED/comparison_to_b00_seed17.json`
- Preserved reporting-failure record:
  `reports/yolov8_uav/Y8-UAV-P09-ATTENUATED/scientific_attempt_01_failure.json`
- Local-only visual sheet:
  `outputs/local_context/yolov8_uav_phase11_p09_attenuated/P09_attenuated_visual.png`

The visual sheet uses the same 20 representative TRAIN samples as the frozen
phase-11 visual manifest. It is local and ignored by Git.

## Limitations and decision boundary

- This is one seed. The formal scientific result is
  `NEEDS FULL DATA — INCONCLUSIVE`, never `KEEP`.
- The completed timing epoch measures cost only. Its automatically generated
  metrics remain prohibited and cannot support a scientific decision.
- Additional seeds could test stability in principle, but Miguel closed the
  candidate without them and they are not authorized.
- The registered comparison uses B00-96, while R160 is the provisional P06
  pipeline resolution. A promising result would require a later controlled
  confirmation at the ultimately selected resolution.
- Validation remains within the five known UAV sources. Hurricane Laura stays
  sealed until the entire pipeline and thresholds are frozen.
- P09 mean, blur, black, and unchanged are separate logical rows. This work
  does not advance them or close the P09 family.

## Closure and next gate

`Y8-UAV-P09-ATTENUATED` is closed. Its formal result remains
`NEEDS FULL DATA — INCONCLUSIVE`; its operational pipeline decision is
`REJECT`; B00 remains unchanged; and no additional attenuation seed will be
run. This closes only the attenuated row, not P09 mean, blur, black, unchanged,
or the whole P09 family.

No next local candidate has been selected or authorized. A repeat, another
seed, another candidate, and Hurricane Laura remain unauthorized. Any future
candidate requires a separate explicit authorization from Miguel.

## Reproduction of no-training checks

```bash
.venv/bin/python scripts/audit_yolov8_uav_phase11_p09_attenuated.py
.venv/bin/python scripts/audit_yolov8_uav_phase11_p09_attenuated_loader.py
.venv/bin/python -m unittest discover -s tests -p 'test_yolov8_uav_phase11_p09_attenuated.py'
```

The timing runner is intentionally one-shot and now refuses reuse:
`scripts/run_yolov8_uav_phase11_p09_attenuated_timing.py`.

The scientific runner is intentionally one-shot and now refuses reuse:
`scripts/run_yolov8_uav_phase11_p09_attenuated_scientific.py`.
