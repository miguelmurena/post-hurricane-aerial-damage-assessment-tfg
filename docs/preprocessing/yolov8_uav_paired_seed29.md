# Paired second seed: R160, H/V flips and fixed crop alerts

Status: **PENDING**. Miguel authorized preparation and manual execution on
2026-09-14. This additive experiment preserves all seed 17 code and evidence.
No further seed, candidate, threshold change or final-event evaluation is authorized.

## Question and interpretation

Replicate the strict-source R160 versus R160 + H/V comparison with seed 29 for
both models. Measure whether the previously observed magnitude of severe-building
recovery and extra false alarms under the fixed OR rule persists with a second
training seed. OR sensitivity cannot decrease relative to either constituent by
construction; this is a replication of the benefit/workload tradeoff, not a test
that OR can increase recall. There is no approved false-alarm budget or automatic
KEEP decision. The original within-source flips rejection remains unchanged.

The seed 17 result is retained in the final report beside seed 29. Report paired
differences against each seed's own control and descriptive means/ranges across
both seeds. Do not choose the better seed, ensemble across seeds, pool repeated
buildings into 6,484 independent observations, or treat five orthomosaics as five
independent hurricane events. Both seeds reuse the same 3,242 development
buildings (757 severe); Laura remains sealed.

## Fixed protocol

- Five original leave-one-whole-orthomosaic-out development folds; original
  building, source, group and input/target hash checks. No split regeneration.
- Ten new runs: five ordinary R160 controls, then five R160 H/V flips models.
  Both scientific model seeds are 29; flip draws also use seed 29. The native
  ordinary no-replacement loader is preserved, including its own seeded index
  generator. Its per-epoch order need not change across scientific seeds.
- Same pretrained local weights, four-class alpha-aware model and loss,
  optimizer/schedule, CPU, batch 16, workers 0, 30 epochs, zero native augmentation.
  Original 160 px crop, alpha validity, RGB/255 and evaluation targets remain
  unchanged. No resampling or bootstrap.
- H/V reflections use the exact registered transform, independently with
  probability 0.5, TRAIN only. No interpolation or validation augmentation.
  The seed 17 audit of all 12,968 sample/transform states and its reviewed visual
  evidence remain applicable to the unchanged transformation algebra. The new
  model-free loader audit checks seed 29's actual draws, aligned validity,
  unchanged validation tensors and both trainers' sample order.
- Both new models log actual batch identities and optimizer updates. Expected
  total: 13,344 optimizer updates over 300 epochs. Each flips run requires its
  completed, hash-verified seed 29 ordinary control; seed 17 is only an argument
  and timing template for the new controls.
- Fixed epoch 30 (`epoch29.pt`) and confidence 0.50; original inference floor,
  NMS and evaluation mask IoU remain unchanged. No validation-selected
  checkpoint or threshold. Completed prediction caches cannot silently be
  repaired by inference if their integrity artifacts are missing.

The original four-class/segmentation evaluation and safety crop-alert evaluation
are separate endpoints. A crop alert is activated by any class 2/3 prediction
with confidence >=0.50 in either paired model. Target class and target-mask IoU
are never used in this decision. They may be used for scoring and subsequent
visual review. Crop alerts assume existing building crops and do not establish
full-scene building discovery. Neither classifier output is rewritten.

Full metrics include pooled/equal-source F1, weighted F1, balanced accuracy,
per-class precision/recall/F1, confusion matrices, calibration, segmentation
metrics and missed buildings, with source/event/modality breakdowns. Apply the
existing individual-flips screen unchanged: better pooled severe recall,
nonincreasing dangerous false negatives, equal-source macro F1 delta >=-0.01,
and supported exact severe-class/source recall drop no worse than -0.05 for
support >=20. No screen result automatically establishes KEEP.

The OR report includes severe misses, precision, false alarms, additional
reviews and severe buildings recovered versus each constituent, by source,
event and true class. It reuses the same 56 previously selected representative
buildings; new prediction examples require review after execution. This error
review set is not a prevalence estimate.

## Manual execution and time limit

Run `scripts/run_yolov8_uav_paired_seed29.sh` with `/bin/bash`. One invocation
selects only one unfinished condition block. It first completes controls, then
stops. A later manual invocation of the same command completes flips and produces
the report with both seeds. Completed runs are verified and reused. A partially
started training is never automatically resumed or restarted.

Each invocation includes preflight, training, evaluations and report within a
five-hour supervised window. Conservative admission estimates avoid starting a
run unlikely to fit; a process-group deadline also stops slow native operations.
Remaining unstarted runs or pending fixed evaluations can be completed by a later
invocation. A hard stop during training may leave an incomplete run requiring
review; the time limit does not promise five complete models per invocation.

Historical five-run training times were approximately 4 h 28 min for controls and
4 h 14 min for flips, plus checks/evaluation. Expect around 4.5 hours per block and
9 hours total under similar conditions, with a maximum of five hours per manual
invocation. No dependency installation, network, publishing or Git mutation.

## Implementation and local handoff

- `configs/yolov8_uav_paired_seed29.json`: fixed treatment and authorization.
- `scripts/yolov8_uav_paired_seed29_trainer.py`: original native loader and
  alpha-aware model, with traces for both treatments.
- `scripts/yolov8_uav_paired_seed29_runtime.py`: provenance, input/target/loader
  audits, training and immutable fixed-evaluation cache checks.
- `scripts/run_yolov8_uav_paired_seed29.py` and its shell entry: manual block
  selection, deadline supervision and progress synchronization.
- `scripts/report_yolov8_uav_paired_seed29.py`: complete paired-seed report.
- `tests/test_yolov8_uav_paired_seed29.py`: scope, deadline, no-repeat,
  two-invocation orchestration, cache corruption and endpoint boundaries.

All generated evidence stays ignored under
`outputs/local_context/yolov8_uav_paired_seed29/`. Runtime registration freezes
new code/config/tests and inherited evidence before manual execution. The local
execution plan, workflow and candidate state record authorization and progress.
