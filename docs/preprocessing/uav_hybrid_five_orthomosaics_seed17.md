# Corrected whole-orthomosaic comparison — fixed 4+1, seed 17

Experiment: `UAV-HYBRID-FIVE-ORTHO-R160-S17`, prepared 2026-10-11;
scientific **PENDING**, manual execution only.

Miguel clarified that the requested macro F1 must cover the entire orthomosaic
set. The earlier fixed Kennedy repeat is valid single-source evidence but did
not satisfy that population request. This corrects evaluation coverage without
changing the historical training recipe or selecting sources by performance.

## Five rounds, four training sources and one evaluation source each

| Evaluation orthomosaic | TRAIN buildings | Evaluation buildings |
|---|---:|---:|
| Kennedy Green | 2,254 | 988 |
| San Carlos | 2,665 | 577 |
| Ft. Myers | 2,481 | 761 |
| Ida | 2,900 | 342 |
| Idalia | 2,668 | 574 |

Each round trains on the other four complete orthomosaics. All models use the
same source split in that round; the held-out source changes between rounds.
Every building is evaluated exactly once by a model that did not train on its
source. **Whole-set macro F1 pools predictions for all 3,242 buildings** before
calculating per-class F1 and its four-class mean. The mean of the five source
macro F1 values is a separate metric, also reported. No single-source DINO
score is reported as a five-source result.

## Reuse and exact remaining budget

All five YOLO controls and MobileNet fits already completed the same fixed 30/
seed 17/R160 protocol. Both latest Kennedy classifier repeats reproduced their
historical predictions and all 30 training states exactly. Reuse latest Kennedy
MobileNet/DINO and the other four original MobileNet results. Verify all saved
artifacts and provenance, and reuse the complete original YOLO masks per fold.
Only **four new DINO fits, 30 epochs each (120 epochs)** remain. They start from
the original local pretrained DINO weights, not previous UAV checkpoints.

Existing global results cover all 3,242 buildings: YOLO macro F1 **0.423580**,
full MobileNet **0.516572**. DINO whole-set macro F1 is pending until 5/5 source
folds finish. Its Kennedy 0.314707 is not substituted for missing folds.

New DINO results go to a separate ignored root. Historical cancelled-fold
directories/markers, consumed old launch gates and completed fixed-Kennedy
records remain unchanged; the clarified wider scope is a new preparation,
not continuation through a cancelled directory. No completed fit is repeated.

## Fixed methodology and required evidence

No INNER split/early stopping. Always epoch 30, seed 17, CPU/fp32/four threads,
batch 16, historical full-network AdamW/cosine recipe. Validation loss is logging
only, with no checkpoint, threshold or hyperparameter selection. Plain R160,
predicted-mask bounding-box ROI, original alpha/IGNORE 255 rules, fixed 0.50
localization/mask matching and four-class argmax remain unchanged. No
augmentation or rejected preprocessing step is introduced.

Audit complete source/building/group/exact-hash isolation in every round and
unique full evaluation coverage. All buildings, including misses and extra
detections, contribute to end-to-end evaluation. Require pooled/equal-source
and per-source/event/modality results, macro/weighted F1, balanced accuracy,
per-class precision/recall/F1/confusion, conditional calibration with its
excluded-miss denominator, mean/foreground/per-class IoU, Dice, coverage/misses,
mask AP, severe recall/FN/false alerts and existing four minority safeguards.
Use the same representative samples for paired visual comparisons. No automatic
KEEP or architecture winner. Final decision remains PENDING until full review.

These are known development sources, one seed, no independent overfitting
control or independent-seed robustness. In-sample TRAIN proposals, upstream
annotation-centered crops, possible pretraining overlap and unknown cross-source
flight/perceptual relationships remain limitations. Source grouping is not an
unseen-event evaluation. Hurricane Laura stays sealed with zero final-event
asset/class-distribution/metric reads.

## One manual command

1. Press Command+Space, type Terminal, press Enter.
2. Paste the complete command and press Enter:

```bash
bash "/path/to/research-workspace/scripts/run_uav_hybrid_five_orthomosaics.sh" all
```

3. Keep Terminal open, power connected and lid open. DINO runs San Carlos,
   Ft. Myers, Ida and Idalia in this fixed order, 30 epochs each. No confirmation
   word is requested. On success expect `TERMINADO: cinco ortomosaicos`.
4. If `DETENIDO` appears, preserve files and share the message; never relaunch
   a partial run. No automatic retry/resume or extra fold/seed.

Report: `outputs/local_context/uav_hybrid_five_orthomosaics_seed17/resultado_es.md`;
metrics/provenance in `comparison.json`. All generated artifacts stay ignored.
Preparation and saved-result verification prohibit model construction/forwards.
No download/install, external GPU/service, Git/remote, publishing or deployment.
Runtime for the four missing folds is unmeasured; Kennedy timing is context only.
