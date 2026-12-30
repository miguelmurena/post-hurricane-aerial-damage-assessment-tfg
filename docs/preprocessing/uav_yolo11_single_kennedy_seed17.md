# One manual YOLO11 training against the paired YOLOv8 and YOLO26 results

Current progress (2026-10-06): `COMPLETED_REVIEWED`. One manual 30-epoch run and
its fixed 988-case evaluation are complete; the original scope is consumed.
Formal `PENDING`; retain YOLOv8 as reference for this source/seed. Review below.
The preparation instructions describe the prior authorized manual block; they
do not authorize another run, download, model, fold or seed.


ID: `UAV-YOLO11-SINGLE-KENNEDY-R160-S17`. Formal decision: `PENDING`.
Miguel requested: "vale, prepara el siguiente experimento para que lo ejecute
en mi terminal" after reviewing the completed one-run YOLO26 comparison.
This authorizes preparation and one manually launched YOLO11n-seg training
with its fixed evaluation. Assistant scientific execution remains prohibited.
The previous YOLO26 result and its scientific decision remain unchanged.

## Hypothesis and exact comparison

YOLO11's native nano segmentation may preserve roof boundaries and severe-damage
recall better than the completed YOLO26 result under the same frozen budget.
This hypothesis is untested. The primary reference remains historical YOLOv8n-seg;
YOLO26 is an additional completed comparator, not a new training or inference.

Use the same preregistered Kennedy Green fold: 2,254 TRAIN crops from the other
four sources, 988 VALIDATION crops from Kennedy Green, Hurricane Ian. Validation
contains 365 no damage, 403 minor, 196 major and 24 destroyed buildings. Reuse
the exact sample IDs, original source/building/duplicate-group boundaries,
Pillow 9 target masks and four preregistered representative samples. No split
rebuild. Parent registration checks all frozen input/reference artifacts; the
completed YOLO26 receipt and its 1,032 artifacts are also verified without a model.

Compare only these same 988 cases in all three models. Never compare this score
with a pooled five-source score. One source and one seed do not establish a
global model ranking, uniformly unseen-event generalization or full-image building
discovery. Crops are centered using annotations; prediction receives only RGB.
Laura remains sealed. Pretraining-corpus overlap is unknown.

## Frozen scientific recipe

Original tight polygon/zero context, R160, RGB/255, `alpha > 0`, black invalid
RGB fill, `IGNORE=255`, rejection only when more than 50% of the building polygon
is alpha-invalid. No augmentation, contrast, denoising, DSM, loss search or
threshold search. The approved rejected preprocessing steps remain rejected.

Adapt the full native model from the exact official COCO checkpoint to four
damage classes. Transfer every compatible tensor exactly; only documented
classification-head shape changes initialize anew. No random backbone fallback.
Native mask assignment and alpha-masked instance loss are retained. YOLO11 uses
the standard segmentation head and DFL; inference uses `end2end=False` and NMS
IoU 0.70, as specified before outcomes in the parent native model config.

CPU/fp32/four threads, batch 16/workers 0, seed 17, AdamW through the registered
auto rule, 30 epochs, no early stopping and no wall-time limit. Save all 30
checkpoints. Evaluate fixed epoch 30, confidence 0.50, mask match IoU 0.50, proposal
floor 0.001, max 300 and retina masks. `best.pt` is not selected or evaluated as
another endpoint. The other models' outcomes do not select a different epoch.

Native box/seg/cls/DFL train/validation losses and their sum are plotted.
The installed standard head logs semantic loss zeros without an auxiliary
semantic head; those zeros are uncomputed terms, not perfect semantic accuracy,
and are excluded from the plotted total. Training diagnostics do not change the
fixed final checkpoint. There is no separate real-data timing training: this
requested block contains exactly one scientific fit. YOLO11 runtime is unmeasured;
no duration derived from YOLO26 is asserted as a YOLO11 estimate.

## Manual weights and compatibility

No new package installation is required. YOLO11 weights are absent at preparation.
The launcher asks for the exact manual input `DESCARGAR` before one download of:

`https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n-seg.pt`

Published size approximately 5.90 MiB; hard acquisition bound 10,000,000 bytes.
Full pinned SHA-256:
`55ed65c56c91713d23e8402371c6c49a6fd84f257f7dce452e8d70e41dcbe152`.
Weight location: ignored
`outputs/local_context/uav_native_instance_screen_seed17/weights/yolo11n-seg.pt`.
Official source and Ultralytics AGPL-3.0/Enterprise terms are recorded in the
unchanged parent config/protocol. The consent receipt identifies the exact model,
URL, hash, byte bound and source pins. TLS certificate verification stays enabled
with the already installed certifi trust roots. No downloader is active before
consent; no automatic download retry, partial overwrite or package installation.

This permission step is explicitly required by repository `AGENTS.md`:
"Before downloading data, installing a new dependency, or accessing any
external service, explain what is needed, why it is needed, what it may change,
and request Miguel's explicit authorization."
Preparation/testing perform no actual download or external access.

After acquisition, the same manual command performs the real-weight compatibility
check using two artificial R160 inputs: COCO80/native standard head, full exact
transfer to four classes and finite outputs. No UAV inference occurs in that
check. A passed receipt is reused; failures stop before scientific training.
The scientific fit starts fresh from official weights, not a timing/check sample.
All training/inference run inside the offline guard and shared execution lock.

## Evaluation and evidence

Severe recall/omissions and false severe alerts remain the primary safety
endpoint. Report macro/weighted F1, balanced accuracy, per-class precision,
recall and F1; confusion matrix with misses; calibration and mask AP; building
coverage/missed rate; foreground/background mean IoU, per-true-class foreground
IoU and Dice; source/event/UAS slices. All slices use the selected source/event.
Geometry retains the historical matched-instance definition, not a new pixel
semantic metric. Wrong classes, missing buildings and extra detections count.

Report frozen severe/minority safeguards against YOLOv8, plus the analogous
diagnostic comparison against YOLO26. Neither comparison automatically declares
`KEEP`, a winner, another seed or another model. Save raw instances/masks and
independently reconstruct all metrics from them without loading a model.

Use the same four representative RGB/GT/predicted-mask panels for YOLO11 and
the available existing YOLO26 panels. Historical YOLOv8 raw masks were not
archived; preserve its original mask metrics and disclose the unavailable
paired boundary visualization. Do not invent reference masks or rerun inference.

## Exact manual command

Open Terminal, paste this block and press Return:

```bash
cd /path/to/research-workspace
bash scripts/run_uav_yolo11_single.sh
```

At `Autorización:`, type `DESCARGAR` and press Return to permit only the specified
weight download. The same command then checks compatibility, trains epochs 1/30
through 30/30 and evaluates 988 cases. Keep Terminal open and the Mac powered.
`caffeinate` prevents idle sleep. Completion prints
`TERMINADO: un entrenamiento YOLO11 de 30 épocas` and the absolute report path.

Local ignored output folder:
`outputs/local_context/uav_yolo11_single_kennedy_seed17/`.
Files include frozen references/registration/audit, download/check receipts,
`run/` checkpoints/loss curves/raw masks/predictions/runtime/metrics,
`comparison.json` and `resultado_es.md` with all three models.

Optional offline verification: `bash scripts/run_uav_yolo11_single.sh verify`.
It does not load a model, download or train. A complete result is verified and
displayed without rerunning. A partial download/check/training requires review;
do not repeat or resume automatically. There is no next model/fold/seed loop.

## Preparation checks and handoff

Sixteen targeted tests pass, covering exact one-run/manual scope, source/reference
pairing, cached-mask arithmetic and tamper refusal, single-fit orchestration,
completion reuse, interruption and unrelated-state preservation, DFL/semantic
CSV behavior, explicit download consent, HTTPS/size/hash integrity and refusal
to retry/overwrite. The trainer/validator/final-checkpoint/CSV/plot integration
uses only artificial temporary images, alpha, labels and random architecture
weights. Simulated download fixtures never contact a server. These are software
checks, not UAV efficacy measurements or use of official YOLO11 weights.

New config, Python/shell launcher, tests and this protocol. README and the formal
UAV registry receive additive progress records. Three ignored continuity files
record the new exact owner-authorized manual scope while retaining completed
YOLO26 and unrelated histories. Parent and YOLO26 sources/configs/results are
unchanged. All binary/model/data artifacts remain ignored and untracked; no Git
mutation, publication or deployment.

Next already authorized action: Miguel launches the one-run command. The first
weight download still requires the exact manual consent above. Any extra model,
fold, seed, partial retry/resume, new dependency/external action, scientific
adoption or final-event access requires separate explicit authorization.


## UAV-YOLO11-SINGLE-KENNEDY-R160-S17 — completed and reviewed — 2026-10-06

Execution `COMPLETED_REVIEWED`: one manually launched YOLO11n-seg training,
30 epochs/checkpoints and one fixed evaluation on the registered 988 Kennedy
Green cases. The exact same-fold historical YOLOv8 and completed YOLO26 results
are reused. Manual scope is consumed; new execution gates are closed. Formal
scientific decision remains `PENDING`. Recommendation: retain YOLOv8n-seg as
reference on this source/seed; the result does not justify adopting YOLO11.

| Metric | YOLOv8n-seg | YOLO26n-seg | YOLO11n-seg |
|---|---:|---:|---:|
| Macro F1 | 0.296081 | 0.295429 | 0.261256 |
| Weighted F1 | 0.341202 | 0.360816 | 0.322529 |
| Balanced accuracy | 0.466214 | 0.396715 | 0.416172 |
| Combined major/destroyed recall | 0.681818 | 0.568182 | 0.600000 |
| Building coverage | 0.979757 | 0.923077 | 0.979757 |
| Missed-building rate | 0.020243 | 0.076923 | 0.020243 |
| Mean foreground/background IoU | 0.575533 | 0.536921 | 0.568382 |
| Foreground IoU | 0.811073 | 0.757582 | 0.808184 |
| Dice | 0.884074 | 0.828851 | 0.882503 |
| Dangerous severe misses | 70 | 95 | 88 |
| Total false severe alerts | 310 | 151 | 254 |
| Unmatched buildings | 20 | 76 | 20 |
| Mask mAP50:95 | 0.203632 | 0.196394 | 0.177682 |
| Detection calibration ECE | 0.478815 | 0.485537 | 0.509466 |

| True class | Support | YOLOv8n-seg precision / recall / F1 | YOLO26n-seg precision / recall / F1 | YOLO11n-seg precision / recall / F1 |
|---|---:|---:|---:|---:|
| no damage | 365 | 0.497317 / 0.761644 / 0.601732 | 0.532348 / 0.789041 / 0.635762 | 0.463696 / 0.769863 / 0.578785 |
| minor damage | 403 | 0.400000 / 0.079404 / 0.132505 | 0.442308 / 0.114144 / 0.181460 | 0.365854 / 0.111663 / 0.171103 |
| major damage | 196 | 0.273438 / 0.357143 / 0.309735 | 0.378947 / 0.183673 / 0.247423 | 0.215278 / 0.158163 / 0.182353 |
| destroyed | 24 | 0.078431 / 0.666667 / 0.140351 | 0.066298 / 0.500000 / 0.117073 | 0.061983 / 0.625000 / 0.112782 |

| True class | YOLO11 foreground IoU |
|---|---:|
| no damage | 0.818613 |
| minor damage | 0.814359 |
| major damage | 0.789581 |
| destroyed | 0.697809 |

YOLO11 confusion matrix, including missing matches:

| True / predicted | no damage | minor damage | major damage | destroyed | missed |
|---|---:|---:|---:|---:|---:|
| no damage | 281 | 34 | 28 | 17 | 5 |
| minor damage | 217 | 45 | 37 | 96 | 8 |
| major damage | 61 | 16 | 31 | 82 | 6 |
| destroyed | 0 | 4 | 4 | 15 | 1 |

All four frozen safeguards against YOLOv8 fail: severe recall does not improve,
dangerous misses increase, macro F1 falls more than 0.01 (-0.03482496), and the
supported major-damage class loses more than 0.05 recall (-0.19897959). Destroyed
recall delta -0.04166667 is within that cell's floor but does not rescue the joint
requirement. Exact major classifications decline 70/196 to 31/196; destroyed
16/24 to 15/24. Combined severe detection counts either severe class as a severe
alert, hence 150/220 to 132/220. These are different classification endpoints.

Paired raw-prediction transitions: YOLO11 recovers 11 severe misses from YOLOv8
but loses 29 detections, net 18 additional dangerous omissions. Both match 968
buildings, but YOLO11 recovers 17 and loses 17 different matches. False severe
alerts fall 310 to 254 (178 matched safe buildings plus 76 unmatched alerts for
YOLO11). Compared with YOLO26, YOLO11 recovers 25 severe misses and loses 18,
net seven fewer dangerous omissions; false severe alerts rise 151 to 254.
YOLO11 improves mask geometry and coverage versus YOLO26, but its macro F1 is
lower. The diagnostic YOLO26 safeguards pass three of four; macro F1 floor fails.
This is a tradeoff, not dominance over either reference on every endpoint.

Independent result review PASS: 1,033 artifact hashes, 41 source/receipt pins,
original input/reference registration, 988 saved masks reconstructed into all
metrics, exact paired reference IDs, separate plain-Python classification,
confusion/geometry/severe arithmetic for all three models, both safeguard sets,
30 native CSV epochs/checkpoints and resolved training arguments. Source and
group overlap is zero; Laura asset reads remain zero. No new model load,
training, inference or external access during review. Unchanged executable
sources retain the 16 preparation tests; post-run checks validate the actual
artifacts and metrics instead of repeating training.

The owner's explicit DESCARGAR download receipt verifies the official pinned
weight, 6,182,636 bytes. Compatible transfer: 510 exact tensors, with 51 documented
classification-head shape changes for four classes; no random backbone fallback.
This completed download/check permission does not authorize another acquisition.

YOLO11 training wall time including epoch validation is 5,464.313 s (91.07 min,
about 1 h 31 min). Epoch validation callbacks sum to 555.083 s (9.25 min), already
included. Separately unlogged final inference is additional. Sampled process
RSS peak is 701,644,800 bytes (701.6 MB), not whole-machine memory.

The four preregistered representative panels and native loss plot were visually
reviewed. The minor example is classified as destroyed; the major example also
uses the destroyed class. Boundary discrepancies and correct no-damage/destroyed
examples are descriptive only. Historical YOLOv8 raw masks were not archived,
so paired visual boundary comparison with that reference remains unavailable.
Validation instance loss rises from its epoch 4 minimum 2.46554 to 5.60804 while
training reaches 0.23953; validation classification loss rises from epoch 5
minimum 1.11435 to 2.19968 while training reaches 0.06039. This suggests overfitting
under the fixed recipe, without selecting an earlier checkpoint or threshold.
The standard YOLO11 head has no auxiliary semantic loss; logged semantic zeros
are uncomputed terms, not perfect accuracy, and excluded from the plotted sum.

Calibration is diagnostic detection confidence versus a class-correct mask match,
not four-class probability calibration: YOLO11 Brier 0.488788 and ECE 0.509466.
Source/event/modality slices coincide with Kennedy Green/Hurricane Ian/UAS;
these are not independent additional populations. All registered metrics and
per-class IoU are preserved in the ignored result JSON.

Limits: one source/seed, known development events, R160 annotation-centered crops,
architecture-specific native losses/heads, unknown pretraining overlap and missing
historical reference-mask visuals. This is a fixed-budget system comparison,
not a general architecture ranking, full-image discovery or final-event evaluation.
Validation confidence: share with caveats. No automatic KEEP/REJECT or method
change. Original code/config/checkpoints/masks/results are preserved. No new
Git operation, publication or deployment. Local review:
outputs/local_context/uav_yolo11_single_kennedy_seed17/completion_review_20261006/
validation.json and revision_es.md. Any extra model, fold, seed, retry/resume,
external action, scientific adoption or Laura access requires separate explicit
authorization. The next already authorized action is to review this completed
comparison; no additional experiment starts automatically.
