# YOLOv8 segmentation → MobileNet / DINOv3 damage classifiers

This is the completed frozen-encoder block. Miguel subsequently requested full
classifier training as in the earlier experiments; the separate current block
is [the five-source full-training hybrid protocol](uav_hybrid_finetune_seed17.md).
Its new configuration does not replace these completed results.

Current progress (2026-10-06): shared segmentation and both classifiers completed
and independently reviewed. DINOv3 completed 20:08–20:09 with one frozen encoder
extraction and one 30-epoch seed 17 linear head, fixed epoch 30. All artifacts,
paired populations, masks, probabilities, predictions and 988-case metrics verify
without executing a model; independent decision-metric arithmetic also passes.

| System | Macro F1 | Severe recall | Severe misses | Severe false alerts |
|---|---:|---:|---:|---:|
| Historical YOLO | 0.29608 | 68.18% | 70 | 310 |
| YOLO → MobileNet | 0.36834 | 40.00% | 132 | 99 |
| YOLO → DINOv3-S | 0.49067 | 58.64% | 91 | 113 |

DINO has the highest macro F1 under this recipe and detects more severe cases
than MobileNet, but both hybrids fail three of four preregistered safeguards
against YOLO. Retain YOLO as the reference for this source/seed; formal decision
**PENDING**, no automatic pipeline adoption or claim about unseen events.

The unchanged shared 3,242-case cache reproduces the historical YOLO results;
all 2,254 TRAIN buildings have usable proposals and no class/source exclusions.
Stage runtimes before completion verification: segmentation 75.2536 s,
MobileNet 102.3507 s, DINO 57.8150 s. Both failed segmentation attempts are preserved.
**All stages in the prepared scope are complete.** No new training or inference
is pending. Optional offline reconstruction of the saved results:

```bash
cd /path/to/research-workspace
bash scripts/run_uav_hybrid_single.sh verify
```

Miguel explicitly requested “haz que no tenga que escribir ninguna autorizacion”.
Named commands use that preference, without an input prompt or confirmation
word. Reissuing a completed scientific-stage command verifies its saved result
and does not repeat that stage. The `verify` command reconstructs the comparison
offline; expected: `REVISIÓN OFFLINE; ningún modelo ejecutado` and the report
path. Both hybrids and YOLO include all 988 buildings, misses and extra proposals.

Prepared 2026-10-06. ID `UAV-HYBRID-SINGLE-KENNEDY-R160-S17`.
Scientific decision **PENDING**. Miguel requested preparation of these two
hybrid systems. Preparation does not authorize assistant scientific execution.
Manual execution uses the named stage command without a second confirmation.
The current launch policy supersedes the typed-consent instructions in the
historical preparation/repair/review sections below. Scientific settings stay
frozen; incomplete stages and changed artifacts still require review.

## Question and controlled comparison

Can a separate pretrained damage representation improve severe-damage recall
over the existing YOLOv8 damage head while preserving the same localization?

| System | Localization | Damage classification |
|---|---|---|
| Historical reference | Completed Kennedy YOLOv8n-seg, fixed epoch 30 | Original four-class YOLO head |
| Hybrid MobileNet | Exact same frozen YOLO checkpoint/proposals | Frozen MobileNetV3 Small ImageNet1K V1 + one new linear head |
| Hybrid DINO | Exact same frozen YOLO checkpoint/proposals | Frozen DINOv3 ViT-S/16 LVD-1689M + one new linear head |

MobileNet hypothesis: supervised lightweight roof-texture representations may
distinguish damage better after explicit localization. DINO hypothesis:
self-supervised patch representations may better preserve severe damage cues.
These are preregistered hypotheses; both observed hybrid results below fail the
severe damage criteria under this recipe. Both encoders are
frozen and in eval mode, with a common four-class linear head/optimizer/budget. This comparison
measures frozen representations under this recipe, not maximum performance
after full fine-tuning. The earlier full-fine-tuned MobileNet and dense DINO
decoder results are different experiments and are not substituted for these arms.

Official sources consulted with Miguel's separate authorization:

- [MobileNetV3 Small, Torchvision](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html).
- [DINOv3, author repository](https://github.com/facebookresearch/dinov3).
- [Ultralytics instance-segmentation outputs](https://docs.ultralytics.com/tasks/segment/).

The installed versions remain pinned in the new config; consulting current
documentation does not upgrade packages or change the historical YOLO model.
The DINO candidate is **ViT-S/16**, not S+/16, and uses the already acquired
web-image checkpoint, not a satellite-pretrained checkpoint. Existing licenses
and acquisition provenance remain applicable. Pretraining overlap is unknown.

## Data and leakage boundary

Use the same first whole-source fold as the completed YOLO26/YOLO11 comparisons:
2,254 TRAIN buildings from four development sources and 988 VALIDATION buildings
from Kennedy Green, Hurricane Ian. Validation support is 365/403/196/24 for
no/minor/major/destroyed damage. Seed 17; fixed epoch 30, confidence 0.50 and
ignore-aware mask matching IoU 0.50. All 988 validation buildings count.
Do not compare a Kennedy score with the historical pooled five-fold scores.

Reuse the frozen manifests, identity/source/equivalent/duplicate grouping,
RGB/validity/labels and exact Pillow 9 target masks. Source and group separation
is re-audited; no final-event assets are opened. Hurricane Laura remains sealed.
One source and one seed cannot establish unseen-event generalization or a final
architecture choice. A 10/20/30% subset would change the already registered
paired population; this first diagnostic uses the existing complete source fold.
Additional source folds, subsets and seeds require a new approved scope.

The existing R160 inputs were centered using annotation locations. The hybrid
does not receive a target polygon/mask/box/label during prediction, but the
initial image selection already narrows the localization problem. This is
crop-level localization, not discovery of every building in complete imagery.

## Shared YOLO stage and classifier input

No YOLO training. Load only the completed Kennedy TRAIN-only checkpoint
`epoch29.pt`, representing the 30th training epoch, verified by full SHA256.
It used the held-out source only for diagnostics; neither checkpoint nor
threshold was selected from that source. Infer each of the 3,242 development
inputs once with the historical CPU/batch 16/R160 recipe: proposal floor 0.001,
NMS IoU 0.70, max 300, retina masks, standard head. Cache actual masks, original
YOLO scores and proposal order. Both classifiers reuse this exact cache.

Historical raw YOLO masks were not archived, so preparation required a separate
manual segmentation stage to materialize predicted ROIs. That stage is now
completed and verified. Before any classifier runs, saved validation masks must reconstruct the historical
coverage, confusion matrix, severe recall, F1, balanced accuracy and IoU/Dice
within the registered strict tolerance 1e-8. Any mismatch stops for review;
do not silently replace the baseline, change the inference recipe or retry.
Real-checkpoint reinference parity passed on all registered metric groups.

Classifier input is the **bounding box of the predicted mask**, fit inside 160
with bilinear RGB, nearest-neighbor validity, centered black padding, and black
invalid RGB reset after resizing. RGB outside the predicted polygon but inside
that box remains visible. No GT box fallback, GT masking, exterior attenuation,
context search or class-dependent crop. This is a new predicted-ROI hypothesis,
not reinstatement of rejected annotation-exterior masking. It adds a second
resampling and may enlarge fragmented or overly small detections; report this
limitation. Both arms receive identical pixels and ImageNet mean/std normalization.
The controlled R160 input intentionally differs from nominal pretrained transforms.
The comparison with YOLO tests the combined ROI+classifier system; it does not
separately attribute any gain to recropping versus representation.

TRAIN supervision selects the first confidence-ranked proposal with score≥0.50
and ignore-aware mask IoU≥0.50. Only TRAIN annotations enter that association.
Use one proposal per training building; no proposal means excluded classifier
training input, not an oracle crop. Save attrition by event/source/damage class
and stop if any class has no usable TRAIN proposal. Never change thresholds
or introduce fallback after observing that result. Both heads have the same
selected TRAIN IDs. These proposals are **in-sample within TRAIN**, not
cross-fitted. This can make their quality more optimistic than held-out
proposals; it is a train/validation distribution limitation, not permission to
use validation for fit. Completed segmentation retained all 2,254 TRAIN buildings,
with zero exclusions in every source/class cell and no fallback.

At validation classify **every** cached proposal, including unmatched false
detections. No GT chooses which proposal receives a category. No classifier
probability threshold or damage-informed NMS. Argmax softmax gives the category;
the original YOLO score remains the localization eligibility/ranking score.
YOLO is itself trained on damage classes, so its proposal scores are not a
new independently trained one-class building detector. The geometry/coverage
must remain identical in both hybrids and the control. Changing a damage class
cannot rescue a building that YOLO missed.

## Classifier recipe and evaluation

MobileNet: frozen `features → avgpool → flatten`, 576 dimensions. DINO:
frozen timm `vit_small_patch16_dinov3.lvd1689m`, average final patch tokens,
384 dimensions, excluding CLS/register prefix. Strict local weight load;
no random pretrained fallback or implicit Hub access.

Train one Linear(C, 4) per encoder: CPU/fp32/4 threads, batch 16, seed 17,
30 epochs, unweighted cross entropy, AdamW lr 0.001/wd 0.0001,
cosine schedule to 0.00001, without-replacement epoch shuffle, no augmentation
or feature standardization. Save all 30 head checkpoints and loss curves.
Held-out loss is logging-only on detected target proposals, with its denominator
explicit. No early stopping, best-checkpoint selection, threshold selection,
loss grid, balancing, shadows, flips or retrospective adjustments.

Primary: combined major/destroyed recall including localization misses and safe
misclassifications. Report macro/weighted F1, balanced accuracy, per-class
precision/recall/F1, confusion matrix including misses, severe FN and false
alerts (matched safe buildings plus unmatched severe detections), source/event/UAS
slices, mask AP, coverage/missed rate, mean/foreground/per-true-class IoU and Dice.
Geometry is the existing matched-instance metric, not five-class semantic mIoU.
Classifier softmax ECE15/Brier/NLL is a separate conditional diagnostic on matched
detected targets: disclose numerator, denominator and excluded misses. Detection
calibration uses the original YOLO localization score and class-correct match;
it is not four-class softmax calibration. AP ranks by localization score here.

Reproduce metrics independently from saved masks and probabilities, without
loading a model. Save the same four preregistered visual examples, both hybrid
outputs, shared YOLO overlays and actual predicted classifier inputs. Minority
class attrition and safeguards are mandatory. Runtime records separate shared
YOLO inference, feature extraction, head training and softmax evaluation, plus
process peak RSS; plot losses. No duration estimate is claimed before measurement.

Keep the existing severe/minority safeguards against the same-source YOLO:
strict severe-recall improvement; no increased severe FN; macro F1 drop≤0.01;
major/destroyed recall drop≤0.05 in source/class cells with support≥20.
Passing a one-source/seed screen does not automatically adopt a system or launch
another seed. Decisions stay PENDING until reviewed. Report both hybrids, every
tradeoff and all failed safeguards, without an automatic winner.

## Manual steps for Miguel

No installation/download needed: both weight files and isolated timm/safetensors
are already local and hash-verified. All scientific stages are offline. Missing
or changed resources stop; there is no automatic acquisition or overwrite.

1. Open **Terminal** with Spotlight (Command+Space, type `Terminal`, press Return).
   Keep the Mac connected to power, the lid open and Terminal open.
2. All prepared stages are completed and reviewed. To reconstruct the saved
   comparison offline, paste this block and press Return:

   ```bash
   cd /path/to/research-workspace
   bash scripts/run_uav_hybrid_single.sh verify
   ```

   It starts directly, without any confirmation word. Expected:
   `REVISIÓN OFFLINE; ningún modelo ejecutado` and the absolute `resultado_es.md`
   path. The report contains YOLO and both hybrids on 988 cases. This command
   does not train or execute a model. Review the recorded tradeoffs before
   defining any new scientific experiment.

Budget: one shared 3,242-case YOLO inference pass, two encoder extractions and
two classifier trainings, 60 total head epochs; zero new YOLO trainings.
Shared segmentation runtime 75.25 s; MobileNet 102.35 s; DINO 57.82 s. Reissuing a
completed stage only verifies its saved result.
If a stage is interrupted or prints `DETENIDO`, preserve its files and share
the message; partial stages block retry/resume and further stages until reviewed.
No automatic stage transition, installation, download, final-event access,
Git mutation, publication or deployment.

## DINO completed and both hybrids independently reviewed — 2026-10-06

Miguel's direct DINO command completed 20:08–20:09, without a typed confirmation.
One frozen DINOv3 ViT-S/16 LVD1689M extraction and one 30-epoch seed 17 linear head,
fixed epoch 30. All prepared stages now completed and reviewed; no remaining
stage in this scope. Scientific decision **PENDING**. Both hybrids fail three
of four registered safeguards; retain YOLO as this source/seed reference.
DINO has the highest observed macro F1 here, not an adopted final architecture.

| Metric | YOLO | YOLO → MobileNet | YOLO → DINOv3-S |
|---|---:|---:|---:|
| Macro F1 | 0.29608054 | 0.36834053 | 0.49066946 |
| Weighted F1 | 0.34120244 | 0.43359475 | 0.47681143 |
| Balanced accuracy | 0.46621446 | 0.42631185 | 0.54604660 |
| Combined severe recall | 0.68181818 | 0.40000000 | 0.58636364 |
| Severe true positives | 150 | 88 | 129 |
| Severe FN | 70 | 132 | 91 |
| Severe false alerts | 310 | 99 | 113 |
| Building coverage | 0.97975709 | 0.97975709 | 0.97975709 |
| Missed-building rate | 0.02024291 | 0.02024291 | 0.02024291 |
| Ignore-aware mean IoU | 0.57553309 | 0.57553309 | 0.57553309 |
| Foreground mean IoU | 0.81107347 | 0.81107347 | 0.81107347 |
| Dice | 0.88407379 | 0.88407379 | 0.88407379 |

DINO versus YOLO: macro F1+0.19458892, weighted F1+0.13560899, balanced
accuracy+0.07983214, severe recall−0.09545455, severe misses+21, severe false
alerts−197. DINO versus MobileNet: macro F1+0.12232893, severe recall+0.18636364,
41 fewer severe misses and 14 more false alerts. DINO false alerts 113=76 matched
safe buildings+37 unmatched detections; YOLO 310=238+72, MobileNet 99=68+31.
These are recorded tradeoffs, not permission to change thresholds or priorities.

Paired severe-case audit against YOLO (same 220 targets):106 detected by both,
44 detected only by YOLO, 23 detected only by DINO, 47 missed by both. The net 21
additional misses therefore include both rescued and newly missed cases.
Against MobileNet:72 detected by both, 16 only by MobileNet, 57 only by DINO,
75 missed by both. Fixed masks/confidences are identical for all 3,024 proposals;
all 988 targets, 20 localization misses and 131 unmatched eligible detections count.

| Class | Support | DINO precision | DINO recall | DINO F1 | YOLO recall | MobileNet recall |
|---|---:|---:|---:|---:|---:|---:|
| no damage | 365 | 0.49152542 | 0.87397260 | 0.62919132 | 0.76164384 | 0.85753425 |
| minor damage | 403 | 0.48076923 | 0.24813896 | 0.32733224 | 0.07940447 | 0.27543424 |
| major damage | 196 | 0.47441860 | 0.52040816 | 0.49635036 | 0.35714286 | 0.28061224 |
| destroyed | 24 | 0.48148148 | 0.54166667 | 0.50980392 | 0.66666667 | 0.29166667 |

DINO major-class recall improves by 0.16326531 (support 196), but destroyed recall
decreases by 0.12500000 (support 24), breaching the allowed 0.05 drop. Severe-recall
improvement and severe-FN non-increase also fail; only the macro F1 floor passes.
MobileNet fails the same three safeguards, with both severe class cells below
the floor. Zero TRAIN exclusions in every source/class remain verified.
Exact major-class recall and combined severe recall differ: YOLO major↔destroyed
confusions still count as severe detections. Thus better four-category labeling
can coexist with lower severe sensitivity; no metric inconsistency is implied.
The destroyed sample remains small and does not establish stable superiority.

DINO confusion matrix, columns no/minor/major/destroyed/missed:

```text
319  36   5   0   5
222 100  69   2  10
 49  32 102   8   5
  0   5   6  13   0
```

Class-dependent maskAP50/50:95: YOLO 0.34483122/0.20363235,
MobileNet 0.24567519/0.14482811, DINO 0.38714783/0.20712958. Geometry, coverage,
missed rate and per-true-class foreground IoU remain identical in every pooled/
source/event/UAS slice; class-dependent AP may change with labels.
Conditional DINO softmax calibration on 968 detected targets excludes 20 misses:
ECE15=0.06979234, multiclass-sum Brier=0.54769025, NLL=0.92686470, versus
MobileNet 0.17381737/0.66014145/1.17855407 on the same detected-building population.
These diagnostics are distinct from YOLO detection-confidence calibration.
Main end-to-end metrics above retain all 988 targets and extra detections.

DINO stage runtime 57.815033 s before completion-verification overhead:
extraction 53.968673 s, head fit/checkpoint logging 0.891092 s, softmax 0.001583 s;
process peak RSS 317,931,520 bytes. Saved cache 5278×384, including 2254 TRAIN and
3024 VAL proposals; probabilities 3024×4. All 30 checkpoints preserved; final
head metadata epoch 30/seed 17, weight 4×384/bias 4. Exact local pretrained weight,
frozen/eval extraction provenance and feature-item sequence verify. Both local
encoders' actual forward compatibility is now observed. These single-run stage
timings are not a repeated latency benchmark or a joint system inference time.

Same four preregistered overlays and DINO loss curve visually reviewed. Example
GT classes 0/1/2/3 receive 0/2/2/3: the minor example is overcalled major; the major
and destroyed examples receive their exact categories. Four examples do not
override 988-case results. TRAIN loss 0.96216 → 0.51565; detected-only VALIDATION
loss 1.11664 → 0.92686, with fluctuations and a persistent gap. Epoch 30 remains
fixed; no early-stop, alternative checkpoint, balancing, new seed or recipe.

Independent saved-mask/probability/record/metric reconstruction PASS for both
heads with all model loaders/forwards forbidden. A separate validator recomputes
confusion, per-class precision/recall/F1, macro/weighted F1, balanced accuracy,
coverage and severe misses without the project metric helpers: PASS for all
three systems. Direct confusion arithmetic also verifies 129 severe detections,
91 misses and 76 matched-safe false alerts.729 source/weight pins and 12,990 input/
reference pins verify; current source/building/equivalent/duplicate separation
PASS, zero Laura asset reads. No scientific inference/training, pretrained model
load, download or installation by Codex. Code unchanged; prior 39 hybrid tests
PASS, current reconstruction is the relevant check for this review block.

Local review, validation, full comparison and independent/paired arithmetic:
`outputs/local_context/uav_hybrid_single_kennedy_seed17/dinov3_completion_review_20261006/`.
Changed README, this protocol and additive decision registry; three ignored
continuity records synchronized to COMPLETED_REVIEWED, formal PENDING and no
remaining stage. Scientific config/code/registration and completed artifacts
remain unchanged; historical progress below is preserved. Advisor context stays
local and unchanged. No versionable generated/private/data/weight/binary/
credential additions, Git mutation, remote operation, publication or deployment.

Current scope is complete. Retain the recorded comparison and YOLO reference;
no new scientific run is pending. One source/seed, annotation-centered crops,
in-sample TRAIN proposals, frozen encoders and unknown pretraining overlap remain
limits. Neither unseen-event generalization nor full-fine-tuning model ranking
is established. Any further experiment needs a concrete separately defined
scope; no automatic model adoption, extra fold/seed, threshold search, retry,
assistant scientific execution or final-event access.

## MobileNet completed and independently reviewed — 2026-10-06

Miguel's direct command completed 18:58–18:59 without a typed confirmation.
One frozen MobileNetV3 Small extraction, one 30-epoch seed 17 linear head, fixed
final checkpoint; all 988 Kennedy/Ian/UAS validation buildings evaluated.
Scientific decision **PENDING**. Three of four preregistered safeguards fail;
retain YOLO as the operational reference for this source/seed. DINO is unstarted.

| Metric | YOLO | YOLO → MobileNet |
|---|---:|---:|
| Macro F1 | 0.29608054 | 0.36834053 |
| Weighted F1 | 0.34120244 | 0.43359475 |
| Balanced accuracy | 0.46621446 | 0.42631185 |
| Severe recall | 0.68181818 | 0.40000000 |
| Severe FN | 70 | 132 |
| Severe false alerts | 310 | 99 |
| Building coverage | 0.97975709 | 0.97975709 |
| Ignore-aware mean IoU | 0.57553309 | 0.57553309 |
| Foreground mean IoU | 0.81107347 | 0.81107347 |
| Dice | 0.88407379 | 0.88407379 |

Class-dependent mask AP50 falls 0.34483122 → 0.24567519 and AP50:95 falls
0.20363235 → 0.14482811 despite unchanged mask geometry, because damage labels
changed. Both retain 968 matched buildings, 20 localization misses, 131 unmatched
eligible detections and the same confidence 0.50/mask IoU 0.50 thresholds.
MobileNet severe true positives are 88/220 versus 150/220 for YOLO. Severe false
alerts comprise 68 matched safe buildings plus 31 unmatched detections, versus
238+72 for YOLO. Thus fewer false alerts accompany 62 additional severe misses.

| Class | Support | Precision | Recall | F1 | YOLO recall |
|---|---:|---:|---:|---:|---:|
| no damage | 365 | 0.46370370 | 0.85753425 | 0.60192308 | 0.76164384 |
| minor damage | 403 | 0.46835443 | 0.27543424 | 0.34687500 | 0.07940447 |
| major damage | 196 | 0.39285714 | 0.28061224 | 0.32738095 | 0.35714286 |
| destroyed | 24 | 0.14893617 | 0.29166667 | 0.19718310 | 0.66666667 |

No TRAIN minority attrition: all 2,254 selected TRAIN IDs are retained. Both
supported severe validation cells fail the allowed 0.05 recall-drop floor:
major 196 support, delta−0.07653061; destroyed 24 support, delta−0.37500000.
The severe-recall improvement and non-increased severe FN checks also fail;
only the macro F1 floor passes. Per-class F1 improvements do not establish
improved severe-damage sensitivity. The destroyed sample remains small.

Saved confusion matrix, columns no/minor/major/destroyed/missed:

```text
313  42   4   1   5
219 111  51  12  10
 73  42  55  21   5
  5   7   5   7   0
```

Conditional softmax calibration covers 968 detected target buildings and excludes
20 misses: ECE15=0.17381737, multiclass-sum Brier=0.66014145,
NLL=1.17855407. This is not directly comparable with YOLO detection-confidence
calibration; the main comparison above keeps all 988 cases and extras.

Stage runtime 102.350702 s before completion verification: extraction 98.627073 s,
head fit/checkpoint logging 1.318639 s, softmax 0.003468 s; process peak RSS
318,636,032 bytes. Feature cache 5278×576 consists of 2254 TRAIN and 3024 validation
proposals; softmax cache 3024×4. All 30 checkpoints preserved; final head metadata
is epoch 30/seed 17, weight 4×576/bias 4. Exact registered local pretrained weight
and frozen/eval extraction provenance verify. This records actual compatibility
for MobileNet, not yet for DINO.

The same four preregistered overlays and loss curve were visually reviewed.
Masks/crops remain shared; qualitative examples cannot override 988-case results.
TRAIN loss falls 0.87137 → 0.45109; detected-only VALIDATION loss is 1.15224 at
first epoch and 1.17855 at epoch 30, without sustained improvement. This is
consistent with a generalization gap, not a causal diagnosis or permission to
select an earlier checkpoint. No threshold, recipe, epoch or balancing change.

Offline registration/artifact/population/probability/prediction/metric
reconstruction PASS, with model loaders and every model forward forbidden.
729 source/weight pins and 12,990 input/reference pins verify. Source/building/
equivalent/duplicate separation remains PASS; Laura assets unopened. Current
code is unchanged, with prior 39 hybrid tests PASS; saved-result reconstruction
is the relevant check for this documentation/review block. No new scientific
training, pretrained-model load, inference, download or installation by Codex.

Detailed validation/comparison/review are local-only in
`outputs/local_context/uav_hybrid_single_kennedy_seed17/mobilenet_completion_review_20261006/`.
Changed versionable files: this protocol, README and additive UAV decision
registry. Three ignored continuity records updated; frozen config, code,
registration, segmentation and classifier artifacts unchanged. No added
versionable data, weights, binaries, credentials or private advisor material.
One source/seed, annotation-centered crops, in-sample TRAIN proposals, frozen
encoders and unknown pretraining overlap still limit claims. No Git mutation,
remote operation, publication, deployment or automatic scientific adoption.

Next: Miguel runs `bash scripts/run_uav_hybrid_single.sh dinov3` directly;
no authorization word. State/direct-launch gate PASS without starting DINO.
It uses the same masks/IDs and one fixed 30-epoch head; no extra seed/fold/model,
automatic retry, assistant scientific execution or final-event access.

## Checkpoint-loader repair and reviewed zero-work retry — 2026-10-06

The original authorized Terminal attempt at 14:06 failed at 14:07 before the first
image prediction: the historical checkpoint references
`yolov8_uav_validity.ValiditySegmentationModel`, while module-mode execution
imports `scripts.yolov8_uav_validity`. This local adapter is already installed
as project source; it is not a missing external package. Ultralytics' generic
AutoInstall warning does not justify a download or retraining. Existing offline
flags kept installation disabled. The new loader aliases only this historical
namespace during deserialization, restores prior imports afterward, verifies
the existing checkpoint SHA256 and rejects dependency-installation fallback.
The unchanged local alpha adapter is now explicitly included in source pins.

27 hybrid tests pass, including the original 20 and seven regressions for the
actual historical pickle name, namespace restoration, hash/installer rejection,
declined retry preserving locked state, explicitly consented failure archival,
and rejection of any scientific partial output or changed failure evidence.
The actual 3,264,396-parameter/four-class historical checkpoint was loaded once
as a technical read-only compatibility check, with every `nn.Module` forward
disabled: zero forward/inference/training/download/installation. This confirms
deserialization, not scientific reinference parity or classifier efficacy.

All original registered data/reference hashes and scientific settings remain
unchanged. The original registration is archived under ignored
`loader_repair_20261006/`; its technical source revision replaces only the two
repaired modules and adds the unchanged validity adapter pin. The failure log,
consent, status and empty directory remain untouched until separately consented
manual recovery. State remains PARTIAL_REQUIRES_REVIEW with the first stage
consumed, retry unapproved and both classifiers unstarted. No automatic unlock.

Changed: experiment module, Python launcher, tests, this protocol, README and
an additive registry entry; ignored registration/review and the three continuity
records. No scientific config, checkpoint, dataset, split, threshold, alpha rule,
old result or advisor-call note changes. Zero Git/remote/publishing/deployment.
Next exact authorization: the human types REINTENTAR_SEGMENTACION in the reviewed
`retry-segment` command. Other partial stages, another retry, model/fold/seed,
external action, adoption and Laura access remain separately gated.

## Source-path repair and second-attempt review — 2026-10-06

Miguel typed REINTENTAR_SEGMENTACION at 14:55:30 for the first reviewed retry.
That authorization was consumed. Checkpoint deserialization succeeded, but the
attempt stopped at 14:58:46 on its first returned image, before saving any mask.
Ultralytics 8.4.104 routes a Python list of filenames through `autocast_list` and
`LoadPilAndNumpy`. EXIF transpose loses the filename; paths become `image0.jpg`,
etc. This loader also sets its batch size to the full list length. The installed
code implies all 3,242 inputs were submitted as one batch before yielding the
first result, but the failed run saved no case counter. Record inference as
attempted, with unverified count; zero saved masks and zero training are verified.

Input now uses exact, absolute, resolved PNG filenames in local `.txt` lists,
selecting `LoadImagesAndVideos`. A preflight verifies loader type, image mode,
batch 16, unique paths and full coverage before model prediction. TRAIN and
VALIDATION have separate file lists and prediction calls on the same checkpoint;
each of the 3,242 cases is predicted once into one shared cache. This preserves
the historical 988-case validation loader order and batch boundaries. Stored
evaluation records return to manifest order by sample ID for independent mask
reconstruction. No positional guess, generated-filename alias or GT lookup is
used to associate a prediction with a building. Returned unknown, repeated or
missing paths stop. Exceptions now remain in the stage log.

36 hybrid tests PASS. Nine new regression tests cover the installed loader's
actual path-loss bug; real random-parameter, four-class YOLOv8 predictions on 17
artificial PNGs in batches 16+1; spaces, Unicode and repeated basenames across
folders; source duplication/symlinks/overwrite guards; unknown/repeated/missing
result paths; loader preflight before prediction; complete 8-case artificial
segmentation/mask-cache reconstruction despite reversed manifest order; immutable
second-failure/first-archive evidence; interactive consent, cancellation and
post-consent evidence checks; and exception logging. Existing head, alpha,
calibration, pairing and checkpoint-namespace tests remain passing. Python and
shell syntax checks PASS. Artificial predictions validate software only.
The actual shell recovery command reaches this specific review and stops before
any model at the human-only Terminal consent gate when stdin is noninteractive;
failed-stage and first-archive hashes remain unchanged. This check grants no
scientific permission and consumes no new consent.
No pretrained weights or real UAV inference/training were executed during this
repair. No new installation/download or final-event asset access occurred.

All 12,990 original input/reference pins and all unchanged sources/packages/weights
verify. Registration still has 729 source/weight pins, with exactly the two
repaired modules revised. The previous registration and second-failure state
are preserved under ignored `source_path_repair_20261006/`. The historical 988
validation filenames match the registered validation inputs. The existing
source/building/equivalent/duplicate overlap audit remains PASS. Scientific
config, checkpoint, split, alpha policy, thresholds, heads and decision PENDING
are unchanged. Reinference parity and TRAIN proposal attrition remain pending.

Local `source_path_failure_review.json` pins this specific second failure and
the first archive. State remains PARTIAL_REQUIRES_REVIEW with segment consumed
and both classifiers unstarted. `retry-segment` now checks this new review;
the first loader review cannot authorize another attempt. Only a new human
REINTENTAR_SEGMENTACION archives this second empty stage/consent/status/log and
starts one fresh 3,242-case inference attempt. A declined answer preserves the
lock; any saved mask, changed evidence or consumed recovery archive blocks it.
No automatic retry/resume, classifier or later scientific stage is authorized.

Changed versionable files: experiment module, Python launcher, tests, protocol,
README and this registry. Three ignored continuity records and local repair/
registration/review evidence updated. Advisor note and unrelated changes remain
untouched. No data/binary/credentials added to versionable files; no Git/remote,
publication or deployment. Next exact authorization is the reviewed manual
`retry-segment` command above; every further interruption or action remains gated.

## Shared segmentation completed and independently reviewed — 2026-10-06

Miguel separately typed REINTENTAR_SEGMENTACION at 16:24:46. The recovered stage
finished at 16:26:07. Its verified completion receipt contains 3,242 cases, zero
new YOLO trainings, the original checkpoint/config hashes, batch 16 and separate
TRAIN/VALIDATION prediction calls. Runtime 75.253568 seconds includes checkpoint
loading, prediction, mask caching and representative figures; completion/hash/
metric verification adds overhead and is excluded from that recorded duration.

Offline reconstruction PASS with segmenter/encoder constructors and every
`nn.Module` forward blocked. All registered sources/input/reference hashes and
completion artifact hashes verify. Reloaded masks reproduce saved TRAIN
association and validation records. All pooled/source/event/UAS metrics, AP,
calibration, diagnostic thresholds and confusion counts exactly equal the
historical control. All 3,024 validation proposals retain the same class,
confidence and mask statistics. Native YOLO `box_iou` is a separate diagnostic:
the historical record uses the floating native box, while the shared evaluator
uses the predicted binary mask's bounding box. Those fields differ and do not
establish native-box parity; the registered comparison/coverage/AP use mask IoU.
Historical records include additional native-box/pixel metadata and are not
byte-identical to the reconstructed records.

| Validation metric | Historical YOLO | Shared cached YOLO |
|---|---:|---:|
| Buildings | 988 | 988 |
| Matched / missed buildings | 968 / 20 | 968 / 20 |
| Coverage | 0.979757085 | 0.979757085 |
| Macro F1 | 0.296080542 | 0.296080542 |
| Weighted F1 | 0.341202435 | 0.341202435 |
| Balanced accuracy | 0.466214456 | 0.466214456 |
| Severe recall | 0.681818182 | 0.681818182 |
| Severe FN / total severe FP alerts | 70 / 310 | 70 / 310 |
| Ignore-aware mean IoU | 0.575533088 | 0.575533088 |
| Foreground mean IoU | 0.811073471 | 0.811073471 |
| Dice | 0.884073786 | 0.884073786 |
| Mask AP50 / AP50:95 | 0.344831220 / 0.203632348 | 0.344831220 / 0.203632348 |

| TRAIN class | Input buildings | Selected proposals | Excluded |
|---|---:|---:|---:|
| no damage | 1,155 | 1,155 | 0 |
| minor damage | 562 | 562 | 0 |
| major damage | 264 | 264 | 0 |
| destroyed | 273 | 273 | 0 |
| Total | 2,254 | 2,254 | 0 |

All 16 event/source/class cells have zero attrition. This includes the single
Idalia destroyed TRAIN building; its original scarcity remains a limitation,
not a newly dropped example. Four fixed representative overlays and four actual
predicted classifier inputs were visually reviewed. They retain roof/context
RGB, expected aspect padding and visible damage variety. Several damage labels
remain wrong in this control, as the unchanged classification metrics reflect.
The cache is shared by both classifiers; no decision or threshold was selected
from these examples. TRAIN proposals remain in-sample, not cross-fitted.

Both failed attempts retain their original consent/status/log/empty-stage
evidence in separate ignored archives; hashes verify. No classifier has started.
State is PREPARED_REMAINING_STAGES with segment completed and consent consumed,
all execution permissions closed, formal PENDING. MobileNet state gate PASS;
next exact permission is EJECUTAR_MOBILENET in the manual command at the top.
This permits only frozen MobileNet extraction and one 30-epoch linear head on
TRAIN, followed by 988-case fixed evaluation. DINOv3 requires a separate later
consent. Classifier real-weight forward compatibility/efficacy and runtime
remain pending. No repeat segmentation, automatic adoption or extra experiment.

Reviewed existing results only: zero new model loads/inference/training,
downloads/installations or Laura asset reads by the assistant. Existing source/
building/equivalent/duplicate overlap audit remains PASS; alpha/splits/settings
and code pins unchanged. Prior 36 software tests apply to unchanged code; the
new checks are full saved-artifact reconstruction and real-output visual review.
Changed README, this protocol and additive registry record; three ignored
continuity files and local completion-review evidence. No data/weights/binary/
credentials added to versionable files; no Git/remote/publishing/deployment.

## Direct command launch without confirmation words — 2026-10-06

Miguel explicitly requested “haz que no tenga que escribir ninguna autorizacion”.
This instruction supersedes the former typed-consent UI for this prepared hybrid
experiment. `mobilenet` and `dinov3` start immediately when their named commands
are issued; no `input()`, stdin/TTY check, confirmation word, or second approval
prompt occurs. Each command prints its scope and records launch time plus this
user preference in the existing per-stage receipt path. The stage runs only once.
No classifier was started while implementing this UI preference.

Completed commands still verify saved artifacts without retraining. Partial/
running/consumed stages, changed artifacts, existing launch receipts, wrong
candidate/branch and unreviewed retries still stop. A concretely reviewed retry
uses its named command without a confirmation word and preserves failure
archives; this change does not unlock any new partial retry. Locks and offline/
local-weight/Laura guards remain. Review the result before issuing the next
command; there is no automatic stage chain or assistant scientific execution.

The effective launch policy is recorded in the local candidate state as
`MANUAL_COMMAND_NO_CONFIRMATION`, with the exact user request and original
scientific config hash. The frozen config's original approval wording remains
preparation history, superseded by this later user instruction. Its checksum
is preserved so completed segmentation evidence is not rewritten. No change to
data, weights, alpha, split, crop, thresholds, epoch, seed, scientific metrics or
PENDING decision. All 12,990 input/reference pins and segmentation artifact hashes
verify. Registration changes only the launcher source pin; all 729 pins remain.
Original registration/state saved under ignored `command_launch_policy_20261006/`.

39 hybrid tests PASS, including both named classifier CLI paths without input,
direct noninteractive launch, user-preference receipts and overwrite protection,
completed-stage verification without fit, all partial/tamper/offline guards,
reviewed retry archival without input and unchanged mask/alpha/head tests.
Python/shell syntax PASS. Artificial tests only; real classifier weights/forward,
scientific efficacy and runtime remain pending execution by Miguel. No new UAV
inference/training/download/install/Laura access or Git/remote/deployment.

Changed Python launcher, tests, README/protocol/additive registry; three ignored
continuity records and ignored launch-policy/registration/validation evidence.
No versionable dataset/weights/binaries/credentials added. Next action: run the
MobileNet command at the top directly, then review before the DINOv3 command.

## Preparation evidence and changed files

Preparation verification: **43 tests pass** (20 new hybrid tests, 18 common
segmentation tests, 5 alpha tests). Real local audit verifies all 3,242 RGB,
validity, label and exact target-mask assets, the five frozen folds and completed
YOLO reference artifacts; zero registered source/group overlap and zero Laura
asset reads. Registration contains 728 source/weight pins and 12,990 input/reference
pins. These counts describe integrity checks, not model efficacy evidence.

Targeted artificial tests cover predicted-ROI geometry/alpha, frozen real random
architectures, TRAIN-only matching, annotation-free prediction, validation labels
not affecting fit, missing/extra proposal accounting, conditional calibration,
one-head synthetic flow, mask/probability reconstruction and tamper refusal,
separate consent/cancellation, partial-run guards, offline network denial and
unrelated handoff preservation. Alpha-policy tests remain applicable. Full local
data/target/reference hashes and leakage checks are recorded in ignored
`preparation_audit.json`/`registration.json`; no scientific training or UAV model
inference occurs during preparation. Actual local pretrained-weight forward
compatibility and YOLO reinference parity are checked only by consented stages.

New config, experiment module, Python/shell launcher, tests and this protocol;
additive README/decision-registry entries. The two ignored execution records
and candidate-state JSON carry the current preparation gate and preserve prior
YOLO11 and other histories. All masks/crops/features/checkpoints/probabilities/
figures/logs stay under ignored `outputs/local_context/`. No advisor-call content
is copied into version-controlled documentation. External access in preparation
is limited to the separately authorized official documentation reads.
