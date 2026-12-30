# Strict-source R160 + flips: saved-prediction diagnosis

Review date: 2026-09-14. Candidate `Y8-UAV-ORTHO-FLIPS-S17` remains **PENDING**;
the registered single-seed screen remains `FAIL_REGISTERED_CRITERIA`.

## Scope and control

The ordinary control is R160 (160×160), original margin-zero polygon crop,
the fixed alpha-validity treatment, original pretrained YOLOv8n-seg weights
and four-class loss, with no augmentation or replacement sampling. Each
training building appears once per epoch. Its five seed 17 models use exactly
the same held-out orthomosaic as each paired flips model. H/V reflections
are the only experimental change, applied independently with probability 0.5
per axis to TRAIN. All 30 epochs and fixed evaluations are already complete.

This owner-authorized review uses saved predictions only. It does not load
models, infer again, change labels, sweep/select confidence thresholds, modify
the training configuration, or initiate a new candidate/seed. Evaluation stays
at epoch 30, confidence≥0.50 and ignore-aware mask-IoU≥0.50. The highest-confidence
proposal passing both conditions is selected, with ascending class-ID ties.

## Paired numerical evidence

| Population | Missed: control | Missed: flips | Newly missed | Recovered matches | Persistently missed |
|---|---:|---:|---:|---:|---:|
| All 3,242 buildings | 69 | 182 | 163 | 50 | 19 |
| 757 severe buildings | 30 | 61 | 45 | 14 | 16 |

Among 163 new all-class misses, 155 have a geometry-qualified proposal but all
geometry-qualified proposals fall below confidence 0.50; seven have confident
proposals but none passing mask-IoU 0.50; one has proposals failing both criteria.
No new miss lacks cached proposals entirely. Among the 45 new severe misses,
these counts are **40 / 4 / 1** respectively. Newly missed major/destroyed
counts are 33/12. This partitions available cached matches, not the causal
mechanism through which training changed the model.

The 40 severe confidence-filtered cases have median best geometry-qualified
confidence 0.44026 (range 0.00168–0.49983). The highest-confidence geometric
proposal predicts a severe class in 21 (nine major, 12 destroyed), and a
nonsevere class in 19 (seven no damage, 12 minor). Thus recovering a building
detection is not equivalent to recovering severe-damage recognition. Of the
45 newly missed severe targets, 24 were previously flagged severe and 21 were
already underclassified by the control. No new threshold performance is claimed.

| Held-out source | All new misses | Confidence-filtered | Severe new misses | Severe confidence-filtered |
|---|---:|---:|---:|---:|
| Kennedy | 97 | 94 | 17 | 16 |
| San Carlos | 25 | 24 | 9 | 8 |
| Ft Myers | 18 | 16 | 7 | 5 |
| Ida | 11 | 10 | 11 | 10 |
| Idalia | 12 | 11 | 1 | 1 |

Kennedy's net all-class missed increase is 80 (97 new losses minus 17 recovered
matches), explaining 80 of the 113 net increase. Only 3/45 new severe misses
have nonzero native polygon alpha-invalid fraction; this observation does not
justify changing the frozen alpha rule.

The original paired safety decomposition remains 90 new severe failures versus
88 rescues: underclassification 242 → 213, misses 30 → 61, dangerous FN 272 → 274 and
binary severe recall 0.64069 → 0.63804. Pooled macro F1 improves 0.42358 → 0.51708,
but primary recall, FN and supported source/class criteria fail. No automatic KEEP.

## Visual evidence and limitations

The assistant inspected all 10 local contact sheets, comprising 56 paired
original R160 views: all 45 new severe misses; the first hash of a recovered
severe match in each of the three sources where one exists; and the first
four newly missed hashes of each nonsevere class in Kennedy. This deterministic
selection was defined before viewing. It is outcome-stratified and not blinded;
labels were not re-adjudicated and visual-pattern prevalence is not estimated.

Both conditions show the same original image and verified original target
contour. Orange rectangles are saved prediction **boxes**, not masks. The
displayed proposal is the selected operational prediction, or the highest-
confidence geometric proposal if missed, or the highest-confidence cached
proposal if none passes geometry. Saved mask-IoU is printed separately.
Actual predicted mask pixels are absent from these caches; this review cannot
visually establish which pixels caused a mask failure. Near-threshold mask
IoU examples illustrate why a similar-looking bounding box can fail matching.

Views show both high-overlap proposals rejected for confidence and geometric
failures, including thin/partly visible targets and complex roof footprints.
These appearances do not prove a label error, augmentation bug or causal
geometric explanation. Three of the 40 severe confidence-filtered cases also
have a distinct confident but poorly localized proposal. The two matching
criteria must be satisfied by the same proposal.

Caches are post-native-NMS 0.70, confidence floor 0.001 and cap 300. Absence from
the cache would not prove absence of a raw network proposal. Confidence is
not a calibrated probability. One seed and five development sources cannot
establish stability or unseen-event generalization. No final-event imagery
was accessed; existing group/source isolation was rechecked.

## Decision and exact next gate

Retain the ordinary R160 control. The review supports considering a prospective
confidence-decision study for **both** conditions; it does not establish that
lowering the threshold improves the required safety metrics. Any threshold
chosen after inspecting these outcomes must be identified as exploratory and
validated on separate data not used to choose it, with whole-source isolation.
No threshold was selected or changed. Miguel must authorize the concrete next
methodological protocol before implementation or new training/inference.
Bootstrap continuation and positive-loss experiments remain deferred.

## Reproducibility and changed files

Additive diagnostic code and eight passing boundary/association tests:

- `scripts/analyze_yolov8_uav_orthomosaic_flips_errors.py`
- `tests/test_yolov8_uav_orthomosaic_flips_error_review.py`

The diagnostic checks all 100 frozen runtime/input hashes, 10 prediction hashes,
original result hashes, strict fold/source/group membership and paired metadata.
All 56 displayed image and original target hashes pass. Exact original counts
are reconstructed. No frozen executable/configuration or scientific result is
rewritten. The original candidate record and formal UAV registry receive this
review; local execution plan, workflow, state and advisor context are synchronized.

All per-building records, images, Spanish report, selection and review JSON
remain ignored in `outputs/local_context/yolov8_uav_orthomosaic_flips_error_review/`.
No new dataset, weight, image or private row-level artifact is added to source
control. No dependency, network service, Git mutation or deployment is involved.
