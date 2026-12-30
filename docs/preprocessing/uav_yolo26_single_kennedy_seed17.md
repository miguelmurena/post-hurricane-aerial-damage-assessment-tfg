# One manual YOLO26 training paired with the historical YOLOv8 control

**Current status 2026-10-04: COMPLETED_REVIEWED.** The one manual run and fixed
988-case evaluation are complete; the scope is consumed. YOLO26 does not improve
the registered severe/minority safeguards. Formal decision PENDING; retain the
YOLOv8 reference pending owner review. Preparation statements below describe the
earlier preparation stage. See the completed comparison at the end of this file.

Prepared 2026-10-04. ID:`UAV-YOLO26-SINGLE-KENNEDY-R160-S17`.
Miguel explicitly replaced the proposed five-fold run with **one training**
and requested code for his Terminal. Manual scientific execution of exactly
one YOLO26n-seg run is authorized; assistant scientific execution is not.
Scientific decision:`PENDING`. No new scientific run was executed during
preparation.

## Exact comparison

Use the first previously registered source fold, the same one used for the
technical timing. This selection precedes YOLO26 scientific outcomes and is
not chosen from reference accuracy. Keep 2,254 TRAIN crops from the other four
sources and 988 VALIDATION crops from Kennedy Green (Hurricane Ian).
Validation class counts are 365 no damage, 403 minor, 196 major and 24 destroyed.
Each original source/building/group/duplicate boundary remains unchanged.

Reuse the completed YOLOv8n-seg **control for this exact fold**, seed 17, fixed
epoch 30/confidence 0.50. Filter the independently verified cached reference
records to these same 988 IDs. Do not compare the new single-fold score with
the pooled 3,242-case five-fold score. No YOLOv8 training or inference is needed.
The existing controls for the other four sources are historical evidence only.

This is a single development-source holdout and one seed, on annotation-centered
building crops. It reduces compute and source coverage. It does not establish
uniform unseen-event generalization, full-image building discovery or a definitive
best architecture. Laura remains sealed. Pretraining-data overlap is unknown.
The earlier five-fold proposal is superseded for the current requested block,
not erased or retroactively executed.

## Frozen recipe

Reuse the parent native YOLO recipe and validity model without changing it:
plain RGB/255, R160, original tight polygon/zero context, alpha>0, black invalid
fill, IGNORE 255 and rejection only when invalid building-polygon fraction>0.50.
No augmentation, contrast, denoising, loss/threshold/grid search or split rebuild.
Reuse exact Pillow 9 masks and existing development inputs, not new rasterization.

Full four-class fine-tuning from the pinned official YOLO26n-seg checkpoint,
CPU/fp32/four threads, batch 16/workers 0, seed 17, AdamW via the registered auto
rule, 30 epochs and no early stopping. Save every epoch and evaluate epoch 30;
do not select best.pt or the most favorable epoch. Both native training heads
and alpha-safe instance/semantic losses remain. Native one-to-one prediction
uses end2end=True, confidence 0.50, mask match 0.50, proposal floor 0.001,
max 300 and retina masks. Only RGB enters prediction; targets score it afterwards.

YOLO26 CSV loss columns are box/seg/cls/**l1/sem**, rather than YOLOv8's DFL
schema. The separate single-run driver reads/plots all five native components
and their sum, with train/validation curves. It does not invent a DFL loss or
change the native optimization. The older source/config/timing receipts remain
unchanged. The timing checkpoint is never used as scientific initialization.

## Evidence and outputs

Report the existing common severe recall/omissions/false-alert endpoint;
macro/weighted F1, balanced accuracy, per-class precision/recall/F1 and confusion
matrix including missed buildings; calibration/AP when viable; coverage/missed
rate, mean/foreground/per-class IoU and Dice, and source/event/UAS slices.
Source/event slices contain only the selected source/event. Preserve the existing
severe/minority safeguards as diagnostics; a single source/seed cannot auto-KEEP
or automatically select a winner.

Save all predicted instances/masks/confidences, native loss curves, 30 checkpoints,
time and sampled process RSS, plus the same preregistered representative IDs
from this fold. Reconstruct saved-mask geometry and metrics without a model.
Historical YOLOv8 raw masks were not archived: preserve its original mask metrics
and disclose that paired mask-boundary visuals are unavailable. Do not invent
reference masks or run new reference inference. YOLO26 RGB/GT/mask panels remain
available for representative samples.

Outputs remain local/ignored under
`outputs/local_context/uav_yolo26_single_kennedy_seed17/`:
`reference_predictions.json`, `reference_metrics.json`, preparation audit and
registration, `run/` checkpoints/losses/raw masks/metrics/runtime,
`comparison.json` and `resultado_es.md`.

## Manual launch and cost

Open Terminal, paste the whole block and press Return:

```bash
cd /path/to/research-workspace
bash scripts/run_uav_yolo26_single.sh
```

Keep Terminal open and the Mac connected to power. The shell uses caffeinate
on macOS to prevent idle sleep. Expected progress:epochs 1/30 through 30/30,
then evaluation of 988 held-out cases, then `TERMINADO: un entrenamiento YOLO26`
and the absolute report path. No automatic next model/fold/seed starts.

Approximate training-only projection:130.11 minutes (about 2 h 10 min) from the measured
first technical epoch 260.223 s. Initialization is multiplied in that extrapolation;
later epochs may be faster. Validation/final inference add unmeasured cost.
The sampled timing peak RSS was 747.9 MB; neither duration nor memory is guaranteed.
There is no wall-time cutoff. No additional download/install is required.

Optional verification only:

```bash
bash scripts/run_uav_yolo26_single.sh verify
```

This prints `Preparación de un entrenamiento verificada. No se ejecutó un modelo.`
The assistant used only preparation/verification and artificial tests.

The launcher checks current branch, source/config/environment/reference hashes,
exact model/fold/manual authorization and one remaining run before loading the
model. It shares the parent execution lock and blocks external requests. A partial
directory or consumed scope cannot be retried automatically. A complete verified
result is displayed without repeating training/inference. Interruption requires
review; do not rerun to overwrite or resume a partial result.

## Preparation validation and changed files

Eleven tests cover exact one-run/manual authorization, source selection/leakage,
same-fold reference filtering, cached-mask arithmetic/tamper refusal, completion
reuse, interruption without inference/retry, state isolation and native loss
columns. The native trainer/validator/CSV/final-checkpoint/plot integration test
uses only artificial temporary RGB/alpha/labels and random architecture weights.
It is not a UAV scientific run or an efficacy measurement. Parent 53 preparation
checks and the official-checkpoint/timing evidence remain intact.

New versionable files:single config, Python/shell driver, tests and this protocol.
Additive README/current scientific registry records and ignored local continuity
records are updated. No original native source/config is edited; all data/weights/
checkpoints/plots/logs stay ignored. No Git mutation, publication or deployment.

Next **already authorized** action:Miguel runs the above Terminal command once.
Another model/fold/seed, retry/resume, download/install, scientific decision or
final-event access needs separate explicit authorization after result review.


## Completed one-run comparison and artifact review — 2026-10-04

Execution `COMPLETED_REVIEWED`: one YOLO26n-seg training, 30 epochs/checkpoints
and one fixed evaluation on the registered 988 Kennedy Green cases. No other
fold, model or seed started. Historical YOLOv8n-seg predictions for these exact
IDs are reused. The manual scope is consumed; all new execution gates are closed.
Formal decision remains `PENDING`; recommendation: retain the historical YOLOv8
reference for this comparison, without adopting YOLO26 from this result.

| Metric | YOLOv8n-seg | YOLO26n-seg | Candidate minus reference |
|---|---:|---:|---:|
| Macro F1 | 0.296081 | 0.295429 | -0.000651 |
| Weighted F1 | 0.341202 | 0.360816 | +0.019613 |
| Balanced accuracy | 0.466214 | 0.396715 | -0.069500 |
| Combined major/destroyed recall | 0.681818 | 0.568182 | -0.113636 |
| Building coverage | 0.979757 | 0.923077 | -0.056680 |
| Missed-building rate | 0.020243 | 0.076923 | +0.056680 |
| Mean foreground/background IoU | 0.575533 | 0.536921 | -0.038613 |
| Foreground IoU | 0.811073 | 0.757582 | -0.053491 |
| Dice | 0.884074 | 0.828851 | -0.055223 |
| Dangerous severe misses | 70 | 95 | +25 |
| Total false severe alerts | 310 | 151 | -159 |
| Unmatched buildings | 20 | 76 | +56 |
| Mask mAP50:95 | 0.203632 | 0.196394 | -0.007238 |
| Detection calibration ECE | 0.478815 | 0.485537 | +0.006722 |

| True class | Support | YOLOv8 precision / recall / F1 | YOLO26 precision / recall / F1 |
|---|---:|---|---|
| no damage | 365 | 0.497317 / 0.761644 / 0.601732 | 0.532348 / 0.789041 / 0.635762 |
| minor damage | 403 | 0.400000 / 0.079404 / 0.132505 | 0.442308 / 0.114144 / 0.181460 |
| major damage | 196 | 0.273438 / 0.357143 / 0.309735 | 0.378947 / 0.183673 / 0.247423 |
| destroyed | 24 | 0.078431 / 0.666667 / 0.140351 | 0.066298 / 0.500000 / 0.117073 |

Three of four frozen safeguards fail: severe recall does not improve, dangerous
misses increase, and both supported exact major/destroyed class cells lose more
than 0.05 recall. The macro F1 floor passes (delta -0.00065129), which does not
compensate for those failures. Among 220 severe buildings, YOLO26 recovers 17
misses and loses 42 detections compared with YOLOv8; net 25 additional severe
misses. Coverage recovers 17 and loses 73 buildings, net 56 additional misses.
False severe alerts fall 310 to 151, including matched safe-building alerts
238 to 149 and unmatched severe alerts 72 to 2. This is a recall/alert tradeoff.

Independent review PASS: all 1,032 result artifacts and 34 source pins, original
input/reference registration, 988 cached masks reconstructed into all metrics,
exact historical paired reference, separate plain-Python matrix/classification/
geometry/severe arithmetic, all 30 native CSV epochs and checkpoints, resolved
training arguments, closed consumed scope and source/group isolation. No new
model load, training, inference, external access or final-event asset read.
Unchanged executable sources retain the 11 preparation tests; artifact/metric
checks provide the relevant post-run validation instead of repeating training.

Training wall time including epoch validation: 8,940.975 s (149.02 min, about
2 h 29 min). Epoch validation callbacks sum to 626.909 s (10.45 min), already within
that wall time. Final cached inference/review is additional and its elapsed time
was not recorded separately. Sampled process RSS peak 786,677,760 bytes
(786.7 MB); not whole-machine memory. Training-only projection was not a total
runtime guarantee.

The same four preregistered representative panels and native loss figure were
visually reviewed. The minor/destroyed samples and major-to-destroyed confusion
illustrate class/boundary errors; they are descriptive, not a substitute for the
full population. Historical reference masks remain unavailable for paired visual
boundaries. The original loss figure and results are preserved. Validation
instance loss rises from its epoch 4 minimum 2.47934 to 4.44210 while training
loss reaches 0.45517; validation classification loss rises from epoch 5 minimum
1.07562 to 2.55283 while training loss reaches 0.02627. This pattern suggests
overfitting under this recipe. No earlier checkpoint or threshold is selected.
`val/sem_loss=0` is an uncomputed auxiliary semantic validation term: installed
Proto 26 returns semantic logits only in training. It does not mean zero semantic
error; train/validation total loss sums do not include the same terms.

Limitations remain one source/seed, known development events, R160 annotation-
centered crops, unknown pretraining-corpus overlap and missing reference-mask
visuals. This does not rank architectures generally or open Laura. Local review:
outputs/local_context/uav_yolo26_single_kennedy_seed17/completion_review_20261004/
validation.json and revision_es.md. Original comparison/receipt/checkpoints/masks
remain unchanged. Any additional model, fold, seed, retry/resume, external action,
scientific adoption or final-event access needs separate explicit authorization.
