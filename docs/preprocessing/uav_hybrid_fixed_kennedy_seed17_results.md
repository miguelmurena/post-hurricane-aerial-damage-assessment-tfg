# Fixed Kennedy 4+1 repeat — completed review, 2026-10-11

Experiment: `UAV-HYBRID-FIXED-KENNEDY-R160-S17`. Operational status
**COMPLETED_REVIEWED**; scientific decision **PENDING**. Both manually launched
full-classifier trainings finished all 30 epochs. No further training, source,
seed, retry or model execution is authorized.

The [prepared protocol](uav_hybrid_fixed_kennedy_seed17.md) is an immutable
pre-execution record. Its pinned configuration, code and documentation remain
unchanged. This result record reports completion without revising that snapshot.

## Paired evaluation

Four complete development orthomosaics supply TRAIN: San Carlos, Ft. Myers,
Ida and Idalia, totaling 2,254 buildings. Kennedy Green supplies all 988
evaluation buildings, Hurricane Ian / UAS. All 2,254 TRAIN buildings retain an
eligible original YOLO proposal. Both classifiers start from the original local
pretrained weights and train every layer, seed 17, fixed epoch 30, CPU/fp32/four
threads. No INNER split or early stopping; evaluation loss is logging only.
Historical matching four-source YOLO and its masks are reused, with no new
YOLO training or inference. Thresholds and preprocessing remain unchanged.

| Metric | YOLOv8 | YOLO → full MobileNet | YOLO → full DINOv3-S |
|---|---:|---:|---:|
| Macro F1 | 0.296081 | 0.418276 | 0.314707 |
| Weighted F1 | 0.341202 | 0.480293 | 0.378372 |
| Balanced accuracy | 0.466214 | 0.517665 | 0.369062 |
| Major + destroyed recall | 0.681818 | 0.631818 | 0.340909 |
| Severe false negatives, support 220 | 70 | 81 | 145 |
| Severe false alerts, including extras | 310 | 195 | 93 |
| Major recall, support 196 | 0.357143 | 0.474490 | 0.260204 |
| Destroyed recall, support 24 | 0.666667 | 0.541667 | 0.166667 |

Severe false negatives include missed buildings and severe targets predicted as
safe. They are not the number of physically undetected buildings. Geometry is
identical: 968 matched targets, 20 misses, 131 extra eligible proposals, mean
IoU 0.575533, foreground IoU 0.811073, Dice 0.884074 and coverage 0.979757.
Per-class IoU is also identical across the three systems because masks are shared.

MobileNet improves global classification and reduces false alerts, while severe
recall declines by 5 percentage points and severe false negatives increase by
11. DINO has substantially lower severe recall and 75 additional severe false
negatives versus YOLO. Both hybrids fail three of the four preregistered severe/
minority safeguards: severe recall improvement, non-increasing severe FN, and
supported major/destroyed-cell recall floors. Neither establishes a safe
replacement for this YOLO reference. There is no automatic KEEP or winner.

## Reproducibility and overfitting evidence

Both new classifiers reproduce the previous completed Kennedy full-training
results exactly: predictions, metrics, training/evaluation sample lists,
backbone-update evidence, and all 30 epoch model-state hashes, losses, learning
rates and sample orders. Only timings and new-run receipt/configuration metadata
differ. This verifies repetition of the historical recipe; it does not establish
a performance improvement or independent-seed robustness.

| Logged loss | MobileNet | DINOv3-S |
|---|---:|---:|
| TRAIN, epoch 1 | 0.791734 | 0.808358 |
| TRAIN, epoch 30 | 0.005444 | 0.000374 |
| Evaluation detected-only, epoch 1 | 1.241043 | 1.238954 |
| Evaluation detected-only, epoch 30 | 2.177636 | 3.644549 |

The falling TRAIN loss and increasing held-out loss are consistent with
overfitting. Minimum logged held-out loss occurs at epoch 2 for both classifiers;
this is retrospective diagnostic evidence, not checkpoint selection or proof
that an earlier epoch would have higher macro F1. Epoch 30 remains the fixed
evaluated checkpoint. Kennedy must not be used to tune future epochs,
thresholds or hyperparameters under an independent evaluation claim.

Conditional softmax calibration is evaluated on 968 matched detected targets,
excluding 20 misses. MobileNet ECE15/Brier/NLL: 0.347594/0.785565/2.177636;
DINO: 0.489927/1.009290/3.644549. These conditional results do not replace full
population metrics. Per-class precision/recall/F1, confusion matrices, mask AP,
detection calibration, and source/event/modality summaries remain in the saved
per-model metrics and paired comparison, with matching representative visuals.

## Execution and review

Actual batch: 10,522.26 seconds, approximately **2 h 55 min** including checks.
Per-model runtime: MobileNet 7,206.95 seconds (~2 h 00 min), DINO 3,263.69 seconds
(~54m24 s). Each completes 4,230 optimizer steps / 67,620 sample presentations.
All classifier layers are trainable and backbone updates are verified.

The model-free offline reviewer verifies 742 source/weight pins, 22,721 input/
reference pins, paired masks, final epoch 30 checkpoints and complete saved
artifact receipts. An independent standard-library review reconstructs three
metric tables from saved predictions, verifies model/artifact hashes and exact
historical reproducibility: 11 checks PASS. Original implementation evidence
remains 11 scope tests +23 full-training tests +5 alpha tests PASS; unchanged
training code is not retested by running further scientific models.

The review performs zero model construction/forwards, new training, download,
dependency installation, remote/Git mutation or publication/deployment. Original
results and the unexecuted, superseded nested preparation remain intact. All
models, images, generated outputs and private continuity are ignored/local-only.

## Claim boundaries and next action

One fixed Kennedy source/seed is not pooled five-source or unseen-event
evaluation. Kennedy has already informed development. In-sample TRAIN proposals,
annotation-centered upstream crops, possible pretraining overlap and unknown
cross-source flight/perceptual-duplicate relationships remain limitations.
Inherited source/building/group/exact-hash isolation remains verified.
Hurricane Laura stays sealed, with zero final-event asset/class/metric reads.

The requested two-classifier repetition is complete and reviewed. Next action:
discuss the classification/severe-recall tradeoff and loss curves with the
advisor. Scientific PENDING is retained; no further manual command is needed to
finish this experiment and no new scientific scope is authorized.
