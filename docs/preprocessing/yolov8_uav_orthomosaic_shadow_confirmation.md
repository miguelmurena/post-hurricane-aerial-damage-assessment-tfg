# Strict-source YOLO soft-shadow replication: seeds 29 and 43

Date: 2026-10-01. Experiment: `Y8-UAV-ORTHO-SHADOW-S29-S43`.
Scientific decision: **PENDING**. Status: **PREPARED; SCIENTIFIC EXECUTION LOCKED**.
Miguel explicitly authorized preparation of the two-additional-seed confirmation.
This does not authorize scientific training, new inference or another candidate.

## Question, hypothesis and interpretation

Does the seed 17 reduction in severe misses repeat when initialization and
training randomness change, while preserving exact severe-class recognition
across the same held-out development sources? Coherent soft shadows may reduce
illumination shortcuts, but can suppress roof/debris evidence. The exact
seed 17 profile is repeated without tuning its intensity, coverage or probability.

The existing seed 17 result remains unchanged: pooled binary severe recall
0.64069 → 0.67635, severe misses 272 → 245, pooled macro F1 0.42358 → 0.41859.
It **fails** supported exact-major recall safeguards in Kennedy (70/196 → 31/196)
and Idalia (5/24 → 2/24). Repetition measures consistency of both gains and harms;
it cannot retrospectively remove that failure or replace the original criteria.

Reference: [completed seed 17 shadow protocol](yolov8_uav_orthomosaic_shadow_seed17.md).

## Controlled replication and compute scope

Use the existing 3,242 development buildings and five complete orthomosaic
holdouts. The reserved Hurricane Laura event remains sealed. Every building is
held out once per condition and seed. These are repeatedly used development
sources; three belong to Ian, so not every fold holds out an entire event.

| Manual block | Seed | New trainings | Comparator |
|---|---:|---:|---|
| `shadow29` | 29 | 5 shadows | Reuse the 5 verified completed seed 29 ordinary controls |
| `control43` | 43 | 5 ordinary controls | Seed 17 arguments with only seed 43 substituted; not an efficacy comparison |
| `shadow43` | 43 | 5 shadows | Require the actual completed and evaluated seed 43 controls |

The planned scope is **15 new trainings and 15 fixed evaluations, 450 epochs**.
Reusing seed 17 control/shadow and seed 29 control yields 30 total models across
three paired seeds, while retaining **3,242 unique buildings, 757 severe cases**.
Seeds 29 and 43 continue the project's existing seed sequence, rather than being
chosen for favorable new shadow outcomes. No seed 43 control under these strict
folds is currently registered; old within-source controls cannot substitute.

Prior fold wall times project roughly **12–13 hours of new training**, excluding
preflight, evaluation/report overhead and changes in machine load. This is a
feasibility estimate, not a measured runtime for the new seeds. Each manual
invocation retains the inherited five-hour window with conservative admission;
a five-run block can require another invocation if time is insufficient. The
MobileNet-only removal of its time cap does not alter this separate YOLO protocol.
Require at least 5 GB free disk space. Actual times and optimizer work are logged.

## Frozen inputs, treatment and training

- Same manifests, original tight crop, R160 padded geometry, polygons, labels,
  alpha-validity masks and original evaluation targets. No new data materialization
  or split regeneration. Keep `alpha > 0`, invalid RGB black, IGNORE 255 for invalid
  segmentation targets and crop rejection only above 50% invalid building polygon.
- Reuse the exact frozen soft-shadow renderer: TRAIN probability 0.5, hard
  valid-building footprint 10–25%, transmission 0.70–0.85, direction 0–180°,
  edge radius 10/3–20/3 pixels. Change only the RNG seed key to 29 or 43. The
  softened changed-pixel area is not the hard footprint. No flips, brightness,
  rotations, denoising, exterior masking, DSM, resampling or additional treatment.
- Same local pretrained YOLOv8n-seg weights, alpha-aware model/loss, CPU float32,
  deterministic setup, batch 16/workers 0, native sampling without replacement and
  original optimizer arguments. Thirty epochs; preserve every epoch checkpoint.
  New ordinary controls and shadows log actual batches and optimizer updates.
- Fixed epoch 30, confidence 0.50 and mask IoU 0.50. Validation receives no augmentation.
  Do not choose earlier checkpoints, thresholds, seeds or shadow parameters from
  held-out outcomes. The observed training/validation loss gap remains a limitation;
  neither inner-validation selection nor a new loss is introduced in this replication.

## Implementation and immutable control reuse

Historical scripts/configurations/reports remain frozen. A new subclass reuses
the original `FrozenA05ShadowTransform.apply_image` and extends only the
parameter RNG seed. The original seed 17 validator is unchanged. The validity
dataset is constructed through its original factory without treatment, then
the shadow adapter and invalid-pixel restoration are inserted before its final
Format transform for TRAIN only. Validation keeps the original transform chain.
The original segmentation model factory and alpha-aware criterion are retained.

Preparation pins 153 historical/new implementation and evidence hashes and
595 artifacts across 15 reused trainings: completion records, all 480 checkpoints,
logs, available traces/intents/integrities, predictions, summaries and loss curves.
Seed 29 full native sample stream and optimizer positions match the reconstructed
schedule. Seed 17 ordinary controls did not record per-batch identities; their
original provenance and registered argument/data checks remain the reuse evidence.
No new claim of historical seed 17 trace verification is made.

The seed 43 argument template is not a trained comparator. A shadow43 run is
blocked until all five actual seed 43 controls are complete. New completed models,
caches and reports are verified before reuse; corrupt caches are not silently
regenerated. Partial training is neither resumed nor repeated automatically.

## Evidence and preparation validation

Full transform audit: **19,452 renders and 194,520 parameter draws**, covering
all 3,242 potential TRAIN inputs at epochs 0/7/29 for both seeds. All polygons,
validity and labels are unchanged; invalid RGB stays black. Geometry, bounds,
determinism and discrete shadow-coverage tolerance pass.

| Class | Changed valid pixels seed 29 | Seed 43 | Mean absolute RGB change seed 29 / seed 43, uint8 |
|---|---:|---:|---:|
| no damage | 14.561% | 14.525% | 3.2442 / 3.2468 |
| minor damage | 15.374% | 14.390% | 3.3697 / 3.1573 |
| major damage | 14.411% | 15.274% | 3.1900 / 3.3353 |
| destroyed | 15.928% | 15.568% | 3.6785 / 3.4741 |

These statistics include unaugmented appearances and diagnose implementation,
not predictive performance. Minority classes are audited, not discarded.

All ten sheets with the same 50 preselected severe-error examples per seed were
visually inspected. No new clipping or geometric change appears; shadows can
reduce contrast in roof/debris detail. Natural shadows and source-resolution
differences remain. This selected sample cannot estimate prevalence or certify
labels; numerical checks cover all four classes.

Real-loader preflight passes all ten seed/fold checks: **9,726 unique input files,
3,242 original targets and 6,484 clean held-out tensor comparisons**. Building,
source/flight-surrogate and registered duplicate-group isolation pass; no final
event is opened. This verifies frozen grouping, not a new geographic near-duplicate
audit. Original sample schedules and training arguments match paired controls.

Software validation: **19 new tests and 5 alpha tests pass**, plus Python compilation
and shell syntax checks. Tests cover denied preparation-only execution before
worker/model/inference, exact block scope, paired control requirements, seed 17
parameter/pixel parity, seed 29/43 RNG definition and global RNG independence,
model factory, partial-run refusal, three manual blocks without auto-transition,
completed-model reuse, corrupt-cache refusal and report integrity. Recomputed
cached seed 17 metrics reproduce the failed original screen. A complete report
renderer fixture uses historical cached predictions only in a temporary directory;
it is not a seed 29/43 scientific result. **New scientific models, epochs and
inference calls during preparation: zero.**

Ignored evidence lives in
`outputs/local_context/yolov8_uav_orthomosaic_shadow_confirmation/`:
`runtime_registration.json`, `geometry_visual_audit.json`,
`execution_preflight.json`, `visual_preparation_seed29/`,
`visual_preparation_seed43/` and `preparation_validation.json`.

## Evaluation and decision reporting

For every seed and arm report macro/weighted F1, balanced accuracy, per-class
precision/recall/F1/support, confusion matrices, binary severe recall/precision,
severe misses, calibration and source/event/UAS slices. Also retain ignore-aware
mean/foreground/per-class IoU, Dice, building coverage and missed-building rate.
Detection-confidence calibration is diagnostic, not calibrated four-class
probabilities. Do not compare these endpoints directly to MobileNet crop argmax.

Retain each seed's original severe-priority criteria:

1. Pooled binary severe recall strictly improves.
2. Severe false negatives do not increase.
3. Equal-source mean macro F1 delta is at least -0.01.
4. Exact major/destroyed recall delta is at least -0.05 in each source/class
   cell with support at least 20; unsupported cells remain descriptive/included.

Report all failures, including the historical seed 17 failures. The three-seed
summary shows paired mean, sample SD and range, number of improving-recall seeds
and number passing every original check. No unregistered confidence interval,
ensemble, best-seed choice, pooled tripled population or automatic KEEP. Final
decision stays **PENDING** for review of all class/source evidence and curves.

## Locked manual execution procedure

**Do not run scientific commands until Miguel separately authorizes the named
block(s).** The immutable config grants preparation only. The current candidate
state records `authorized_blocks: []`, zero authorized scientific runs and
closed training/inference/external/final-event gates. Future consent is recorded
there for the exact blocks; it cannot be inferred from this preparation.

After authorization, Miguel opens Terminal, keeps the Mac powered with lid and
Terminal open, and copies only the command for the approved block:

```bash
/bin/bash "/path/to/research-workspace/scripts/run_yolov8_uav_orthomosaic_shadow_confirmation.sh" shadow29
```

Later blocks, only when separately authorized, use the same command ending in
`control43` then `shadow43`. Each launch executes one named block; it never starts
the next automatically. The expected result is `COMPLETADO <block>` and its
local `<block>_resultado_es.md`. If the five-hour window ends, consult
`estado_es.md`; another invocation can finish only unstarted work and fixed
evaluations within the existing authorization. A partial training requires review.

The default Python module invocation performs model-free checks only:

```bash
cd "/path/to/research-workspace"
.venv/bin/python -m scripts.run_yolov8_uav_orthomosaic_shadow_confirmation
```

Completion produces per-block reports, three-seed `summary.json` and
`resultado_es.md`, original training/validation curves and the same 50 cached
prediction examples. Human review of new predictions remains pending until
execution. No download, installation, external service, Git mutation or deployment.

## Changed files and exact next authorization

Versionable changes are this protocol, an appended UAV-registry entry,
`configs/yolov8_uav_orthomosaic_shadow_confirmation.json`, six scripts with the
`yolov8_uav_orthomosaic_shadow_confirmation` name (trainer, runtime, audit,
Python driver, shell launcher and report), and
`tests/test_yolov8_uav_orthomosaic_shadow_confirmation.py`.
Four ignored continuity files record preparation consent/progress separately.
Original code, configurations, predictions, checkpoints and unrelated edits are
preserved. Generated data/visuals/models remain ignored; no credentials added.

**Next action requiring explicit authorization:** scientifically execute the
first `shadow29` block, exactly five seed 29 shadow models and fixed evaluations,
paired against the verified completed seed 29 ordinary controls. No authorization
for `control43`, `shadow43`, MobileNet, other models, localization, external
research or final-event access is implied by permission for that first block.
