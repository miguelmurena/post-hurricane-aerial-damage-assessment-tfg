# YOLOv8 localization → fully fine-tuned MobileNet / DINOv3 classifiers

## Completed and reviewed — one DINO training — 2026-10-07

DINO completed all 30 epochs and saved its full final model. The four later
DINO source folds contain only cancellation receipts; none loaded or trained a
model. Five completed MobileNet trainings are preserved. The original terminal
message `DETENIDO: Partial/completed fold; do not overwrite or resume` is the
expected cancelled-fold boundary after saving the completed Kennedy result.
The effective scope is complete: six classifier trainings/180 epochs. No further
manual command or scientific execution remains. Do not relaunch `all` or the
original five-fold DINO command.

The automatic offline reviewer finished at 13:04 Madrid time. A subsequent
independent review checked byte hashes of all six saved full trainings, each
30-epoch trace and backbone-update evidence, and recomputed class counts,
confusion, classification/severe metrics and IoU/Dice from saved predictions.
All checks PASS; no model imports, forwards, new training or final-event asset
reads. The original completed review receipt and reports remain immutable.

Matched Kennedy result: 2,254 TRAIN / 988 VALIDATION, Hurricane Ian, UAS,
seed 17, fixed epoch 30. All three systems use the same masks/proposals and held-out
buildings; pooled five-source MobileNet is not used for this comparison.

| Metric | YOLOv8 reference | YOLO → full MobileNet | YOLO → full DINOv3-S |
|---|---:|---:|---:|
| Macro F1 | 0.296081 | 0.418276 | 0.314707 |
| Weighted F1 | 0.341202 | 0.480293 | 0.378372 |
| Balanced accuracy | 0.466214 | 0.517665 | 0.369062 |
| Major + destroyed recall | 0.681818 | 0.631818 | 0.340909 |
| Severe false negatives / 220 | 70 | 81 | 145 |
| Severe false alerts, including extra proposals | 310 | 195 | 93 |
| Major recall, support 196 | 0.357143 | 0.474490 | 0.260204 |
| Destroyed recall, support 24 | 0.666667 | 0.541667 | 0.166667 |

Coverage is unchanged: 968/988 matched targets, 20 misses and 131 extra
confidence-eligible predictions. Geometry is identical: mean IoU 0.575533,
foreground IoU 0.811073 and Dice 0.884074. Both hybrids improve macro F1 and
reduce false alerts but omit more severe buildings. Each fails three of four
preregistered safeguards; destroyed recall decreases with only 24 examples.
**PENDING** remains the scientific decision; no architecture is adopted.
One source/seed cannot establish cross-event performance. Kennedy was retained
because it was already running, without selection by DINO performance. Laura
remains isolated. Detailed per-class/confusion/calibration/source metrics and
the identical representative examples remain in the ignored saved artifacts.

Measured runtime for the paired full classifier trials: MobileNet 10,021.67 s
(about 2 h 47 min); DINO 6,226.76 s (about 1 h 44 min). These are saved observed durations,
not estimates for future runs. DINO's lower macro F1 than the earlier frozen
trial is not a pure unfreezing comparison: the registered full-training recipe
changes multiple factors, and no alternative checkpoint or recipe is selected.

Local result: `single_dino_scope_20261007/resultado_es.md` under
`outputs/local_context/uav_hybrid_finetune_seed17/`. The automatic source/group
audit verified 740 source/weight pins and 61,636 input/reference pins, zero
source/group overlap and zero Laura asset reads. Subsequent independent review
evidence is `completion_review_20261007/validation.json`. Operational state is
`COMPLETED_REDUCED_SCOPE_REVIEWED`; scientific decision remains PENDING and
new training/inference stays disabled. Documentation and ignored handoff records
are synchronized; pinned runtime/configuration and all completed models are
unchanged. Existing 23 original runtime tests and 8 scope-control tests remain
applicable; this completion block changes records only.

## Owner scope amendment — historical intervention — 2026-10-07

Miguel explicitly reduced DINO to one 30-epoch trial while its first Kennedy
training was running. Keep that training through fixed epoch 30, without a
restart, changed recipe or earlier checkpoint selection. The other four DINO
source folds are cancelled before any model loading/training. Five completed
MobileNet trainings and all shared YOLO masks remain preserved. Effective
executed budget will be six trainings/180 epochs; original ten/300 records below
remain historical. Scientific decision PENDING.

The paired trial compares YOLO, full MobileNet and full DINO on **the same
Kennedy source**:2254 TRAIN, 988 validation targets. Do not compare single-source
DINO with five-source pooled MobileNet. Kennedy was retained because it was the
already-running first fold, not selected from DINO performance. Full layer
training, seed 17,30 epochs, original initialization/optimizer/R160/alpha policy
and evaluation rules stay unchanged. Source/group isolation and Laura remain
protected. One source/seed limits claims about other places or disasters.

The old five-fold loop is already loaded in the running Python process.
`scripts/uav_hybrid_dino_single.py` therefore blocks the four future fold output
directories with explicit `cancelled_by_owner.json` receipts, using the loop's
existing no-overwrite guard. That guard runs before mask processing or model
loading. The current model completes/saves/verifies epoch 30 normally; reaching
the cancelled next fold then produces a controlled `DETENIDO`. No current
weights, pinned training source/config, original launch receipts or checkpoints
are overwritten; there is no interruption or partial resume of the kept model.

A local completion reviewer waits for the original worker to release its
exclusive lock. It verifies the cancelled directories contain only owner
receipts, checks the kept full epoch 30 model and all five MobileNet results,
reconstructs matched-source metrics with model constructors/forwards forbidden,
then records `COMPLETED_REDUCED_SCOPE_REVIEW_PENDING`. Unexpected incomplete or
altered results stay marked for review; no automatic retry or scientific run.
Original pooled MobileNet comparison and logs remain preserved. No additional
manual command or authorization word is needed for the running trial.

Local amendment/controller/evidence and the matched report remain ignored under
`outputs/local_context/uav_hybrid_finetune_seed17/single_dino_scope_20261007/`.
The report is `resultado_es.md` in that folder, with complete metrics in
`comparison.json`. The main result file gains a link after completion. The
original terminal's `DETENIDO` is the expected boundary of the superseded plan;
do not rerun `all` or the original five-fold DINO command to finish it.

Eight new synthetic tests PASS: future-fold guards stop before real model/mask
entry, current training/config survive unchanged, cancellation is idempotent,
later-work/wrong-active-fold guards, watcher lock coordination, incomplete-trial
handling and single-source report pairing with preservation of five MobileNet
results. Original 23 tests remain evidence for unchanged original runtime.
Future initial architecture trials should default to one source partition and
one 30-epoch training per model unless Miguel requests wider confirmation.
This preference does not automatically authorize a new experiment.

## Original five-source preparation — historical scope

Prepared 2026-10-06. ID `UAV-HYBRID-FINETUNE-R160-S17`. Scientific decision
**PENDING**; no scientific training or new YOLO inference during preparation.
Miguel corrected the intended scope: “nono, quiero que los entrenamientos sean
como los que haciamos antes”. This block trains all classifier layers, including
their backbones, on image pixels every epoch. It does not reuse frozen features.

The five-source scope follows the previous complete MobileNet block. Miguel was
offered five sources versus Kennedy only; five sources is the stated working
assumption in the absence of a different preference. Prepared execution is
manual through named commands, with no typed confirmation words, respecting his
earlier explicit preference. On 2026-10-06 he explicitly requested one overnight
command for the entire prepared sequence: `all` runs segment → mobilenet →
dinov3 after saved-result checks, with no intermediate human review. Individual
commands remain available. The scientific recipe and population are unchanged.

## Training and controlled comparison

Ten full classifier trainings: two models × five whole-source folds, seed 17,
30 epochs each, 300 total epochs. Fresh identical pretrained initialization for
every fold; no transfer of learned weights between folds. Each of the 3,242
development buildings is held out exactly once per model. Planned TRAIN
presentations are at most 778,080 and optimizer steps at most 48,780 across both
models; these decrease if a TRAIN building lacks a qualifying YOLO proposal.
Any such exclusion is recorded by source/event/class; loss of an entire TRAIN
class stops the stage. No GT crop fallback or changed matching threshold.

| Held-out source | TRAIN | VALIDATION | Shared YOLO masks |
|---|---:|---:|---|
| Kennedy Green | 2254 | 988 | Completed cache reused, no repeat inference |
| San Carlos | 2665 | 577 | One new pass with its historical TRAIN-only checkpoint |
| Ft Myers | 2481 | 761 | One new pass with its historical TRAIN-only checkpoint |
| Ida source | 2900 | 342 | One new pass with its historical TRAIN-only checkpoint |
| Idalia source | 2668 | 574 | One new pass with its historical TRAIN-only checkpoint |

YOLO stays frozen and is never trained in this block. The four additional
shared mask passes cover 12,968 crops in total, with role-separated batch 16
calls and exact parity checks against each historical held-out result.
Both classifiers receive the same masks, TRAIN associations and validation
proposals in each fold. Every validation proposal is classified; original YOLO
confidence controls eligibility, not classifier softmax. All targets, missed
buildings and extra detections count. Only the user-requested three-stage batch
continues automatically; no automatic retry, extra model, seed or experiment.

Classifier recipe matches the previous plain MobileNet full training:
CPU/fp32/four threads, batch 16 including the final short batch, unweighted cross
entropy, AdamW LR 0.0003/weight decay 0.0001/betas 0.9,0.999/epsilon 1e-8,
foreach disabled, cosine to 0.000003, 30 epochs, deterministic epoch orders,
fixed epoch 30. No early stopping, alternative checkpoint, threshold search,
class balancing or augmentation. VALIDATION loss is logging-only after
image-only prediction; it never affects updates or selection.

MobileNet uses its historical native four-class classifier, including the
pretrained hidden layer, Hardswish and dropout 0.2; all 1,521,956 parameters are
trainable, with normal training-mode BatchNorm. DINO uses the same local
ViT-S/16 LVD1689M weight as the frozen experiment, mean patch pooling and a new
Linear 384 → 4 head; all its classifier/backbone parameters are trainable.
Both start from the original pretrained files, not the previous damage-trained
frozen-head checkpoints. There is no separate frozen feature extraction stage.
TRAIN and evaluation reload predicted ROI pixels; no feature or pixel cache.
First-batch nonzero backbone gradients and changed final backbone state are
required and saved as full-training evidence.

The common full-training recipe is a controlled starting point, not an optimal
DINO learning rate. Compared with the frozen experiment, trainability, learning
rate and MobileNet head structure change together to match the historical full
recipe; gains cannot be attributed solely to unfreezing. The old frozen block
remains immutable evidence. Its Kennedy rows may be compared only with the new
Kennedy rows, not with the new five-source aggregate. Historical crop-only
MobileNet also measures a different endpoint from a hybrid with localization
misses and extra detections.

## Data, evidence and storage

Keep the registered R160/alpha rule: alpha>0, invalid RGB black, target IGNORE 255,
reject only when more than 50% of the building polygon is alpha-invalid. The
predicted-mask bounding box is fit inside 160 with bilinear RGB, nearest validity
and black padding, preserving exterior RGB. No annotation box/mask/label enters
classifier pixels. No rejected contrast/denoising/exterior-masking/augmentation
step is introduced. Original exact Pillow 9 targets are reused without rerasterizing.

Whole-source/building/equivalent/duplicate separation is re-audited. TRAIN
proposals remain in-sample from a detector trained on that fold's TRAIN, not
cross-fitted; this limits transfer interpretation. Crops were annotation-centered
upstream. A single seed with reused development sources and unknown pretraining
overlap does not establish unseen-event generalization or architecture superiority.
Laura remains sealed. Full TRAIN/validation arrays and feature signatures are
never used to choose a different recipe after observing outer-fold results.

Report macro/weighted F1, balanced accuracy, class precision/recall/F1, confusion
including misses, severe recall/FN/false alerts, coverage/missed rate, mean and
foreground/per-class IoU, Dice and class-dependent mask AP, source/event/UAS
slices, equal-source macro F1 and calibration. Conditional classifier softmax
calibration excludes misses and states its denominator. Detection-confidence
calibration is a separate diagnostic. Both models' pooled rows appear only after
all selected folds complete; partial fold scores are never pooled with full YOLO.
The same registered visual examples are used by both classifiers per source.

Prospective safeguards against the same paired YOLO reference remain: severe
recall must improve; severe FN must not increase; equal-source macro F1 drop≤0.01;
major/destroyed recall drop≤0.05 in source/class cells with support≥20. Scientific
decision stays PENDING; there is no automatic winner, KEEP or additional seed.

Around 7 GiB was free at preparation. Preserve one **full epoch 30 model per
training** plus losses, sample-order/state hashes, optimizer-step/presentation
counts, backbone-gradient/update evidence and curves for all 30 epochs. Earlier
full model copies are not retained; this storage difference does not alter
training or the fixed-epoch endpoint. It deliberately prevents retrospective
evaluation of earlier checkpoints from these artifacts. No existing checkpoint
is removed. Space is checked before launch and final save. No runtime estimate
is inferred from the fast frozen-feature tests; actual epoch times are logged.

## Exact overnight command — historical, do not relaunch

Open Terminal; connect the Mac to power and leave Terminal open. Start the shared
mask stage and both complete classifier blocks by pasting this single command
and pressing Return. Keep the laptop lid open; the launcher uses `caffeinate`
throughout the same process to prevent idle sleep:

```bash
bash /path/to/research-workspace/scripts/run_uav_hybrid_finetune.sh all
```

It reuses Kennedy and creates shared masks for the other four folds, then trains
five complete MobileNet classifiers and five complete DINOv3 classifiers,
30 epochs each. No scientific execution occurs while preparing this command.
Expected progress: `TERMINADO: segment`, `TERMINADO: mobilenet`,
`TERMINADO: dinov3`, finally **`TERMINADO: all`** and the combined report path.
There are no confirmation prompts or pauses for human review between stages.
Review all results after the batch. No 5–7-hour estimate is asserted; epoch and
whole-batch times are measured during the actual run.

One exclusive lock covers the full batch. Before starting, validate explicit
current-scope batch authorization, all input/source/weight hashes, partial-folder
guards and each classifier's free-space requirement. Check registration again
before each stage. Completed stages are verified from saved artifacts and never
retrained; new stages run only after saved-result checks of the preceding stage.
Any technical error, mismatch, interrupt or incomplete stage stops the sequence,
preserves outputs/logs and marks the batch for review; no automatic retry/resume.
Failed scientific safeguard scores remain evidence, without changing the recipe
or automatically selecting a model. They do not trigger another experiment.

All outputs remain ignored under
`outputs/local_context/uav_hybrid_finetune_seed17/`. `logs/all.log` contains the
entire sequence, with separate `logs/segment.log`, `logs/mobilenet.log` and
`logs/dinov3.log`. `launch_all.json` records explicit user authorization;
`batch_status.json` records running/complete/partial status; `batch_complete.json`
records duration and the hashes of all stage/fold completion receipts. The
human-readable final comparison is `resultado_es.md`.

## Individual commands and offline review — historical five-source scope

These remain available when running stages individually. From the repository,
run segment first, then the named classifier; each starts only that stage:

```bash
bash scripts/run_uav_hybrid_finetune.sh segment
bash scripts/run_uav_hybrid_finetune.sh mobilenet
bash scripts/run_uav_hybrid_finetune.sh dinov3
```

Expected: five trainings, each with 30 epochs and the text “red completa”, then
the named classifier's completion message. All commands start directly, without
an authorization word. They do not install packages, download weights or access
Laura. Only `all` starts the other named classifier automatically.
If interrupted or DETENIDO appears, preserve the output; partial stages stop
further execution and cannot automatically repeat/resume.

Optional saved-result reconstruction:

```bash
bash scripts/run_uav_hybrid_finetune.sh verify
```

Expected: offline review, no model forward. Completed stage commands likewise
verify their saved results instead of retraining. Outputs stay local and ignored.

## Preparation verification

Sixteen synthetic software tests PASS: actual MobileNet/DINO architectures have
nonzero backbone gradients and updated backbone weights; a complete artificial
image-training flow preserves all 30 epochs and a full final model, counts misses
and low-confidence proposals, reproduces saved metrics without model execution
and rejects altered outputs. Validation logging cannot change training or epoch
selection. Alpha-black and GT-independent pixels, excluded TRAIN proposals,
fold-specific checkpoints/context restoration, historical recipe changes,
storage/tamper/partial/error-log/network guards and direct single-model launches
without input prompts are checked. These are software tests, not UAV convergence,
pretrained fine-tuning efficacy or measured scientific runtime. Seven additional
batch tests (23 total) check ordering, prompt-free execution, authorization,
whole-batch locking, completed-stage verification, partial-folder protection,
source changes between stages, preserved logs and stopping at each failed stage.

The source hashes for the launcher and its tests are refreshed only before any
scientific stage is consumed, preserving their prior source/registration/state
under `overnight_preparation_20261006`. All scientific-config/runtime, input,
pretrained-weight and frozen-result hashes remain unchanged. Explicit continuous
launch authorization is recorded in local state rather than altering the
registered scientific configuration.

Real local preparation verifies the original frozen source/input/cache hashes,
all five historical TRAIN-only checkpoints and source-holdout references. Model
constructors/forwards are forbidden throughout preparation. Zero scientific
training, new UAV inference, download, installation or Laura asset access.
Python/shell syntax and final whitespace/versionable-artifact checks are recorded
in ignored preparation_validation.json. No Git/remote/publish/deploy operation.

New versionable files: fine-tuning config, runtime, Python/shell launcher, tests
and this protocol. README, the formal UAV registry and the frozen block's header
link to this owner-requested block. Three ignored continuity files and local
registration/audit/verification evidence record the exact next manual action.
