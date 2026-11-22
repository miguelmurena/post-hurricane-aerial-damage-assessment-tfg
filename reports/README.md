# Aggregate results

Start with the [experiment index](../docs/experiments.md) to find the matching
protocol and decision. Numbers refer to the population and evaluation rules in
each study. Pooled macro F1 and equal-source macro F1 use different aggregation
rules, and historical within-source and whole-source results have different
evaluation boundaries.

| Evidence | Coverage |
|---|---|
| [Early preprocessing results](preprocessing/) | Alpha validity, geometry, resolution and augmentations. Tables retain aggregate runs, comparisons and confusion counts where recorded. |
| [YOLO series](yolov8_uav/) | B00 and R160 references, phase 10 and 11 candidates, multi-seed confirmations, strict-source split, resampling and repeat-factor summaries. |
| [Reviewed comparisons](comparisons/) | Aggregate exports for the source-held-out pilots, severe-alert analyses, MobileNet classifier, Kennedy models, hybrids and RTMDet. |

Some original result files combine metrics with per-building records. The
exports retain group-level metrics, counts and comparisons. Historical reports
describe what was verified against the original artifacts. Confidence sweeps
and visual review details remain available as historical evidence in the
reports when they informed a decision.

Machine-readable exports preserve the status in the original result file. For
example, the selective-margin export records the pre-review `PENDING` status.
The October 13 [reviewed result](../docs/preprocessing/uav_hybrid_selective_margin_seed17_results.md)
records `REJECT` for that fixed rule at seed 17 after the joint objective failed.

Report future aggregate results by condition, seed and evaluation population.
Include class support, macro and weighted F1, balanced accuracy, per-class
precision/recall/F1, and confusion counts where applicable. Retain metrics by
source/event/modality, segmentation measures and calibration when available.
