# R160 + flips + mild brightness: strict-source seed 17 screen

Date: 2026-09-28. Experiment: `Y8-UAV-ORTHO-FLIPS-BRIGHTNESS-S17`.
Scientific decision: **PENDING**. Preparation does not establish efficacy.

## Hypothesis and scope

Source-dependent exposure may cause a model to use illumination differences instead
of roof damage. Add mild multiplicative brightness to the exact existing H/V flip
profile, preserving small structural cues and geometric targets. This tests whether
brightness adds severe-damage sensitivity to flips under whole-orthomosaic isolation.
It is a plausible next candidate, not an established best augmentation.

Miguel accepted this proposed combination and requested a terminal command. This
narrow authorization covers exactly five new seed 17 models and their five fixed
evaluations, manually launched by Miguel. Preparation starts no models or inference.
It does not authorize later seeds, other candidates, external access, or final-event
access. Historical photometric/flip rejections remain unchanged; this new conditional
combination does not silently reinstate them as KEEP. Earlier failures are not all
attributable to split leakage. Global auto-contrast and median denoising stay rejected.

## Frozen treatment and pairing

- Reuse the five existing R160 controls and five R160 + flips controls at seed 17.
- Train only five R160 + flips + brightness models, 30 epochs each, YOLOv8n-seg,
  CPU, batch 16/workers 0, existing alpha-aware model/loss and native ordinary sampling.
- Leave one entire development orthomosaic out per fold: same 3,242 out-of-fold
  buildings, same manifests, targets, initialization, loss, optimizer, sample order,
  and evaluation as the frozen controls. No repeat sampling or replacement.
- Preserve the existing independent H/V reflection probabilities of 0.5 and their
  per-sample/per-epoch random decisions exactly.
- After flips, multiply all valid RGB channels by one scalar uniformly drawn from
  `[0.90, 1.10]` for every training appearance (probability 1.0). Draws use an
  independent SHA256 namespace keyed by seed, epoch and building. This consumes
  no global random stream. Clip to `[0,255]`, round to nearest integer, cast to uint8.
  Restore alpha-invalid RGB to black; preserve targets and alpha masks after flips.
- Add no contrast, saturation, gamma, shadow, normalization change or rotation.
- Validation images receive neither flips nor brightness. Evaluate fixed epoch 30,
  confidence 0.50 and mask-IoU 0.50; do not select a threshold or best epoch.
- Preserve `alpha > 0`, IGNORE 255 and the existing polygon-invalid rejection rule
  (>50%). Laura remains sealed. Source/flight/duplicate isolation follows the
  frozen audited split, not an assumption derived from augmentation effectiveness.

## Prospective comparison and criteria

The primary comparison is **flips + brightness versus flips**: the incremental
brightness effect conditional on flips. Also compare the combination against
**ordinary R160** to check the total effect. Both comparisons must satisfy the
existing severe-priority criteria:

1. Pooled binary major-or-destroyed safety recall strictly increases.
2. Dangerous severe false negatives do not increase.
3. Equal-orthomosaic mean macro F1 decreases by no more than 0.01 absolute.
4. Exact major/destroyed recall decreases by no more than 0.05 in each source/class
   cell with at least 20 examples. Idalia's single destroyed case is descriptive.

Numerical tolerance for permitted floor boundaries is 1e-12. A pass only supports
further review/confirmation: one seed never triggers automatic KEEP or another run.
There is no brightness-alone arm, so the independent brightness effect and its
interaction with flips cannot be separated. All five sources are development data;
three are from Ian. These results do not establish unseen-event generalization.

Report pooled and per-source/event/modality results, macro/weighted F1, balanced
accuracy, class precision/recall/F1, confusion matrix, severe false negatives,
calibration and the existing ignore-aware segmentation/coverage measures. Preserve
all 30 checkpoints and training/validation losses. The resulting report must be
reviewed together with loss curves and minority-class outcomes before a decision.

## Preparation evidence and local artifacts

The model-free transform audit checks all 3,242 potential training inputs at epochs
0, 7 and 29 (9,726 renders), 97,260 parameter draws, repeatability, exact geometry
and alpha against flips, black invalid fill, and clipping by class. The same 50
preselected severe-error examples are shown as original, flips and flips+brightness
at matched epochs. They are not a prevalence estimate and do not cover all classes;
quantitative transform checks cover all four classes. Brightening may clip highlight
detail even at this mild range; the audit quantifies newly saturated channels.
Parameters are fixed before this audit and are not tuned using held-out examples.

The real-loader preflight verifies all held-out tensors against the existing flips
loader and ordinary R160, checks training targets and first-batch RGB, reconstructs
all 30 native sampling epochs, validates local source hashes and frozen controls,
and checks source isolation. Runtime observes every batch and optimizer step.
All generated images, data, caches, logs, snapshots and model outputs stay under
ignored `outputs/local_context/`; none belong in Git.

Run from Terminal:

```bash
/bin/bash "/path/to/research-workspace/scripts/run_yolov8_uav_orthomosaic_flips_brightness_seed17.sh"
```

The launcher performs preflight then trains/evaluates the five authorized models.
Each invocation is bounded to five hours including checks. It can leave pending
work; repeating the same command reuses completed models and only finishes work
within this authorization. A partial training is never resumed or repeated
without separate review. Keep the computer powered, lid and terminal open.
It installs/downloads nothing. No Git changes or deployment are performed.

Local report: `outputs/local_context/yolov8_uav_orthomosaic_flips_brightness_seed17/resultado_es.md`.
If interrupted: `estado_es.md` and `execution_state.json` in the same directory.

## Preparation completion

All five real-loader folds PASS: 9,726 local inputs and 3,242 original targets
verified; 3,242 held-out tensors identical; no source/group overlap. 160 frozen
source/evidence hashes verified, including both comparator provenance chains.
Tests: 23 experiment tests and 5 alpha-validity tests PASS; shell syntax PASS.
The full report was exercised with cached historical controls in a temporary
fixture, without model loading, inference or writing scientific results.

The 50 fixed severe examples were visually reviewed across five sheets. Clipping
is nonzero: newly saturated valid RGB-channel fractions across audited renders
are 2.1763% no damage, 1.1875% minor, 1.3489% major and 0.2286% destroyed. This is
an implementation diagnostic, not a measured performance effect. No parameter
was adjusted after this audit. Historical control sample order is reconstructed;
those ordinary controls did not log per-batch identities. Future training traces
will verify all presentations and the planned 6,672 optimizer updates.

No scientific training or new inference has started. The next authorized action
is Miguel's manual launch. Subsequent candidate/seed selection remains unauthorized.

Changed versionable files for this block:

- `UAV_PREPROCESSING_EXPERIMENTS.md` (append-only scientific registration).
- `configs/yolov8_uav_orthomosaic_flips_brightness_seed17.json`.
- This protocol document.
- `scripts/audit_yolov8_uav_orthomosaic_flips_brightness.py`.
- `scripts/report_yolov8_uav_orthomosaic_flips_brightness_seed17.py`.
- `scripts/run_yolov8_uav_orthomosaic_flips_brightness_seed17.py` and `.sh`.
- `scripts/yolov8_uav_orthomosaic_flips_brightness_runtime.py`.
- `scripts/yolov8_uav_orthomosaic_flips_brightness_trainer.py`.
- `tests/test_yolov8_uav_orthomosaic_flips_brightness_seed17.py`.

Existing unrelated working-copy changes were preserved. No dataset, model, generated
image, credential or other binary was added to the versionable file set. The four
local continuity records were synchronized; all generated evidence stays ignored.


<!-- ORTHO-FLIPS-BRIGHTNESS-S17-REVIEWED-2026-09-29 -->
## Completed strict-source flips + brightness pilot reviewed — 2026-09-29

**PENDING — both registered comparisons FAIL; KEEP false.** Recommendation:
do not add this exact brightness profile to flips or prioritize another seed.
Five seed 17 trainings and fixed evaluations completed and were verified on
3,242 paired OOF buildings, including 757 severe cases. No new training or
inference occurred during review.

| Metric | Ordinary R160 | Flips | Flips + brightness |
|---|---:|---:|---:|
| Pooled macro F1 | 0.42358 | 0.51708 | 0.51707 |
| Equal-source mean macro F1 | 0.38561 | 0.45902 | 0.44067 |
| Binary severe recall | 0.64069 | 0.63804 | 0.61427 |
| Severe false negatives | 272 | 274 | 292 |
| Exact major recall | 0.31957 | 0.44348 | 0.41522 |
| Exact destroyed recall | 0.68013 | 0.67003 | 0.61953 |

Incremental versus flips: 71 severe recoveries and 89 losses, net 18 additional
severe false negatives. All four registered checks fail. Supported exact-class
recall failures: Kennedy major 91/196 -> 71/196; Fort Myers destroyed 125/148 ->
106/148; Idalia major 6/24 -> 3/24. San Carlos and Ida improve binary severe recall;
Kennedy, Fort Myers and Idalia decline. The single destroyed Idalia case remains
descriptive. Versus ordinary R160: 92 recoveries and 112 losses; five exact-class
source guardrails fail. No metric or endpoint was changed after seeing outcomes.

Weighted F1, coverage and segmentation improve slightly versus flips, but do
not satisfy the registered severe-priority objective. The nearly unchanged
pooled macro F1 hides the poorer equal-source mean and severe sensitivity.
Training losses decrease and remain finite; flips and flips+brightness training
curves are very similar. Validation segmentation plateaus above training, with
mixed differences between treatments. Validation classification is volatile in
Ida and rises late in Kennedy. No validation-to-zero claim or retrospective
checkpoint selection; fixed epoch 30/confidence 0.50 retained.

Verification PASS: 160 frozen implementation/evidence hashes; 9,726 input files;
3,242 original target masks and bit-identical held-out tensors; 160 candidate
checkpoint hashes, 150 epochs and 6,672 actual optimizer updates. Source/group
isolation passes. Full pooled/source/event/UAS/calibration metrics reproduce;
independent class counts, paired transitions and both rule comparisons agree.
All 50 fixed visual examples in three conditions and five loss figures reviewed.
Figures show original target outlines and cached predicted boxes; predicted
mask pixels are unavailable in caches. Total invocation 255.22 minutes;
training 253.11 minutes. Original scientific artifacts and execution code preserved.

One seed on repeatedly used development sources cannot establish statistical
significance or unseen-event generalization. No brightness-alone arm identifies
an independent brightness effect or interaction. This is not a blanket rejection
of photometric augmentation. Flips remains a provisional comparator, not an
automatic KEEP under the severe-priority rule. Laura remains sealed.

Only the UAV registry, this experiment's protocol and four ignored continuity
records were updated; additive review code, figures and evidence remain ignored.
Existing preparation tests (23 experiment, 5 alpha) were unchanged; review checks
validate real completed artifacts instead of repeating unchanged tests. No new
versionable data, binary or credential; no Git/remote/external/final-event action.
All five training authorizations are consumed. Scientific decision remains PENDING
for Miguel's review. Any later seed/candidate or method/threshold change requires
separate authorization; none was prepared or started.
