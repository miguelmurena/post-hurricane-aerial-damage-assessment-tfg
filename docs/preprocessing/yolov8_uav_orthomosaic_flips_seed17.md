# Strict-source R160 H/V flips, seed 17

Date: 2026-09-13. Candidate: `Y8-UAV-ORTHO-FLIPS-S17`.
Scientific decision: **PENDING**. Five new trainings and their fixed evaluations
are authorized for Miguel's manual terminal launch. No model has been trained
or used for new inference during preparation.

## Question and authorization

Miguel selected five R160 + H/V flips models, holding out each complete
orthomosaic once and reusing existing controls after an equivalence audit.
This supersedes automatic preparation of the next bootstrap block: the
bootstrap extension is deferred, with its untested ensemble hypothesis still
PENDING. The severe-positive-loss candidate remains parked.

Exact reflections may reduce dependence on roof orientation without discarding
roof/debris pixels. The earlier five-seed within-source flips comparison had
positive mean equal-source macro F1 (+0.01843), major/destroyed recall
(+0.03768/+0.01111), and seven fewer dangerous false negatives on average, but
its paired macro-F1 interval [-0.00061,+0.03747] crossed zero. Its historical
REJECT decision remains unchanged. This is a newly authorized, separately
registered question about transfer between orthomosaics, not a relabeling of
the old result or a confirmed pipeline change.

## Frozen comparison

- Exactly five new `flips_hv` runs, seed 17, compared with the five verified
  ordinary seed-17 controls from the strict resampling experiment.
- The same 3,242 R160 buildings, original polygons, zero context margin,
  alpha-validity policy, pretrained local weights and four-class loss.
- The same five strict source folds and ordinary native sampling without
  replacement: every TRAIN building once per epoch. No resampling or bootstrap.
- Independent H/V flips with probability 0.5 per axis, using the unchanged
  `FrozenFlipHVTransform` and its seed/epoch/building-keyed private RNG.
  RGB, polygons and alpha validity are transformed together, without interpolation.
- CPU, batch 16, workers 0, 30 epochs, no early stopping, the same resolved
  AdamW arguments, warmup and accumulation. Native augmentation arguments stay
  zero because the exact registered transform is a separate dataset profile.
- Clean, unaugmented held-out tensors. Evaluation is fixed at epoch 30
  (`epoch29.pt`), confidence 0.50, raw confidence floor 0.001, ignore-aware
  mask-IoU 0.50, NMS 0.70 and at most 300 detections.
- No checkpoint, confidence, transformation strength or sample selection using
  the held-out fold. Hurricane Laura remains sealed.

The native TRAIN-loader index sequence is reconstructed without loading a model
and compared against the observed scientific stream at runtime. The historical
controls did not record per-batch identities: exact historical order is inferred
from their pinned native implementation and arguments, not claimed as a
previously observed trace. The new run must observe all 389,040 presentations,
24,390 batches and 6,672 optimizer updates across the five folds.

## Evaluation and decision

Retain Miguel's accepted priority: pooled binary severe safety recall (major
and destroyed predictions both count as flagging severe damage) must improve,
dangerous false negatives must not increase, and equal-orthomosaic mean macro
F1 may fall by at most 0.01 absolute. Exact class/source recall may not fall by
more than 0.05 in cells with at least 20 true buildings. Smaller cells,
including the one destroyed building in Idalia, are descriptive.

Report macro/weighted F1, balanced accuracy, per-class precision/recall/F1,
confusion matrices, severe safety errors, segmentation, calibration and
source/event results. There is one seed per fold, so the screen produces a
pass/fail diagnostic and requires review; it never automatically promotes a
candidate to KEEP. The sources have already been used for development; this
is not an untouched test or proof of unseen-disaster generalization.

## Preparation verification

The real five-fold preflight passed: 9,726 original input assets and 3,242
original target masks are unchanged; source/building/duplicate/flight isolation
and paired control predictions, checkpoints, logs and arguments are verified.
All 3,242 held-out tensors are bit-identical to the ordinary-control pipeline.
Native ordinary permutations agree, and the first actual TRAIN image batch
in each fold exercises the exact flips, aligned alpha, RGB/255 and trace hook.

All four possible states were checked on every one of the 3,242 buildings
(12,968 transformation checks): pixels, alpha, class labels and polygons are
preserved. The same 50 previously selected severe-error examples were rendered
in all four states and visually inspected by the assistant. These illustrations
verify transformation integrity; they neither validate every label nor estimate
model quality or error prevalence. Future prediction-panel review is pending.

The execution tests cover the five-run boundary, time admission and forced
termination, refusal of partial retraining, completed-artifact reuse and
tampering, fixed metric rules, original model/loss factories, ordinary RNG/order,
and the complete report using saved control predictions on both sides. Synthetic
report fixtures never load a model or run inference. Relevant existing alpha,
augmentation and split checks are included in completion validation.

## Time and terminal use

The five current controls took 267.53 minutes of training. Historical flips
training times on 2,270 TRAIN rows were 47.00, 45.40, 45.83, 48.03 and 92.71
minutes. Scaling their median to the five new fold sizes gives 268.48 minutes;
using the mean including the slow run gives 318.73 minutes. This is a planning
estimate, not a measured new timing run. A typical full block is about 4.5 hours
plus checks/evaluation; slower conditions can exceed five hours.

The command caps each invocation at five hours, including preflight and report,
and avoids starting a training when the remaining window is too short by its
conservative estimate. A hard supervisor bounds native work as well. It saves
complete runs; repeating the same command completes only never-started runs or
pending fixed evaluations. It refuses automatic retry/resume of partial training.
If interrupted during a training, share the status for review. Completion of all
five in one invocation is not guaranteed. No next candidate or seed starts.

From any Terminal directory:

```bash
/bin/bash "/path/to/research-workspace/scripts/run_yolov8_uav_orthomosaic_flips_seed17.sh"
```

Keep the Mac plugged in, its lid open and the terminal open. The launcher
prevents idle sleep. Local results, checkpoints, logs, prediction tables,
illustrations and provenance remain ignored under
`outputs/local_context/yolov8_uav_orthomosaic_flips_seed17/`.
The final Spanish report is `resultado_es.md`; a timed/failed block provides
`estado_es.md`. No install, network access, Git mutation or deployment is used.

## Files and handoff

New version-controlled candidates (not staged):

- `configs/yolov8_uav_orthomosaic_flips_seed17.json`
- `scripts/yolov8_uav_orthomosaic_flips_trainer.py`
- `scripts/yolov8_uav_orthomosaic_flips_runtime.py`
- `scripts/run_yolov8_uav_orthomosaic_flips_seed17.py`
- `scripts/run_yolov8_uav_orthomosaic_flips_seed17.sh`
- `scripts/report_yolov8_uav_orthomosaic_flips_seed17.py`
- `scripts/audit_yolov8_uav_orthomosaic_flips.py`
- `tests/test_yolov8_uav_orthomosaic_flips_seed17.py`
- This record and the appended UAV registry entry.

The local execution plan, workflow, state JSON and advisor context record the
owner-approved switch and manual-launch gate. Historical executable/configuration
hashes are preserved. No new Git action or external action is authorized by
the scientific launch request.


Completion verification: 100 runtime/input hashes registered; all 89 historical
bootstrap hashes unchanged. The final real-loader preflight passed again after
registration. All 16 new tests pass. The expanded suite ran 52 tests: 50 pass;
two pre-existing historical advisor assertions require the obsolete global
B00-seed 71 status and already failed against the completed-bootstrap state before
this handoff. These frozen tests were not rewritten. Details and exact names
are saved in the ignored `completion_validation.json`. Python/shell syntax and
whitespace checks pass; all generated artifacts remain ignored. No scientific
run has started. The authorized command is ready for Miguel's terminal.


## Strict-source flips numerical post-run review (2026-09-14)

Five trainings/fixed evaluations completed in 4 h 15 min 32 s; training took
253.5963 minutes. Verification PASS: 100 registered hashes, 9,726 assets,
3,242 original target masks, 160 checkpoint hashes, 150 epochs and 6,672
optimizer updates. Observed ordinary sample streams match the pinned native
reconstruction; paired-control training arguments match. Full metrics and the
fixed decision are reproduced exactly from saved predictions. Original reports
and execution preflight remain unchanged. No new model, epoch or inference.

| Metric | Ordinary control | R160 + flips |
|---|---:|---:|
| Pooled macro F1 | 0.42358 | 0.51708 |
| Equal-source mean macro F1 | 0.38561 | 0.45902 |
| Weighted F1 | 0.47073 | 0.54389 |
| Balanced accuracy | 0.48518 | 0.54044 |
| Binary severe safety recall | 0.64069 | 0.63804 |
| Exact major-damage recall | 0.31957 | 0.44348 |
| Exact destroyed recall | 0.68013 | 0.67003 |
| Dangerous false negatives | 272 | 274 |
| Severe targets without a valid matched detection | 30 | 61 |
| All targets without a valid matched detection | 69 | 182 |

Macro F1 improves in all five orthomosaics, but primary recall and dangerous-FN
requirements fail. Supported exact-recall guardrails also fail for Kennedy
 destroyed (-0.08333, n=24), Ft Myers major (-0.17647, n=51), and Ida destroyed
(-0.13043, n=69). The screen remains `FAIL_REGISTERED_CRITERIA`; scientific
candidate **PENDING**, ordinary control retained, no automatic KEEP. Historical
within-source flips decisions are unchanged. One seed does not establish
stability or unseen-event generalization.

Paired diagnosis: 90 new severe failures versus 88 rescues. Severe
underclassifications decrease 242 → 213, but severe unmatched targets rise
30 → 61. Kennedy contributes 80 of the 113 additional unmatched targets of all
classes (20 → 100). A valid match requires confidence≥0.50 and ignore-aware
mask-IoU≥0.50; these counts alone do not distinguish confidence, geometry or
complete absence of a proposal. Nonsevere targets flagged severe by the
selected matched prediction decrease 426 → 274; this is not the detector's total
false-positive count. These findings are descriptive, not causal proof.

The numerical review leaves future prediction-panel visual review PENDING.
Next gate: Miguel reviews the classification/detection tradeoff before any
further training or method change. Bootstrap and the positive-loss proposal
remain deferred. No final-event read, external service, Git mutation or
publishing. Local detailed evidence: `yolov8_uav_orthomosaic_flips_seed17/postrun_review.json`.


## Strict-source flips cached detection review (2026-09-14)

Saved-prediction numerical and visual review is complete. The ordinary control
is R160 with the fixed margin-zero crop/alpha treatment, no augmentation and
ordinary sampling without replacement. All original paired evaluations remain
at epoch 30/confidence 0.50/mask-IoU 0.50.

All-class new misses 163 minus recovered matches 50 explain the net increase 113.
Of 163 new misses, 155 retain a geometry-qualified proposal below confidence 0.50;
seven fail geometry with a confident proposal and one fails both criteria.
Among 45 new severe misses, 40 have a geometry-qualified low-confidence proposal,
four fail geometry alone and one fails both. The best geometric proposal in
those 40 predicts a severe class in 21 and a nonsevere class in 19. Lowering a
threshold therefore does not automatically recover severe recognition.
Kennedy contributes 80 net all-class misses (97 new, 17 recovered).

The assistant inspected 56 paired examples across 10 sheets: all 45 new severe
misses, three deterministic recovered severe examples and eight Kennedy
nonsevere losses. Original images/targets are verified. Displays show original
target contours and saved prediction boxes; predicted mask pixels were not
cached, so pixel-level predicted-mask review remains unavailable. Selection is
outcome-stratified, not blinded; no labels or training method changed.

Eight diagnostic tests pass; all 100 frozen hashes and original results remain
unchanged, ten prediction caches and strict source/group isolation rechecked.
No model, training, inference, final-event source read or external action.
Scientific decision remains **PENDING**, screen `FAIL_REGISTERED_CRITERIA`,
ordinary R160 retained. Any future threshold study needs an explicit protocol
with separate selection and evaluation; no threshold has been selected or
changed and no further run is authorized. See
[the diagnostic record](yolov8_uav_orthomosaic_flips_error_review.md)
for counts, limitations, reproducible code and changed files.
