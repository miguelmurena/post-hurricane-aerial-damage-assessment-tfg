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

## Which decision to use

Read [decisions.json](decisions.json) by experiment ID for the reviewed status
of the cases below. Paths start at the repository root. The index covers
selected decisions where timing or scope can cause confusion. For other cases
use the [study index](../docs/experiments.md).

- `record` points to the underlying report. Historical audits describe what was
  known at that stage. The selective-margin aggregate export includes the
  reviewed verdict and preserves the earlier label in
  `review.pre_review_scientific_decision`. The original evaluation files
  remain unchanged.
- `reviewed_status` applies only to the named scope. `review` gives the rationale
  and `final_record` links to a later machine-readable verdict when available.
  An operational exclusion can coexist with inconclusive scientific evidence,
  recorded separately as `scientific_result`.

| Earlier record | Reviewed interpretation |
|---|---|
| [P05 geometry](preprocessing/uav_p05_polygon_alignment/summary.json) | The geometry audit allowed testing. The [classifier decision](preprocessing/uav_p05_polygon_alignment/classifier_summary.json) rejected the 10% buffer. |
| [Overnight screen](yolov8_uav/Y8-UAV-OVERNIGHT-R160/screen_review_pending_owner.json) | The [owner review](../docs/preprocessing/yolov8_uav_overnight_r160.md#owner-decision-after-review) excluded A03 and A06. A05 remained inconclusive. |
| [Four-seed flips](yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/four_seed_interim.json) | [Five seeds](yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/five_seed_confirmation.json) rejected flips within known sources. The [source-held-out pilot](comparisons/strict-source-flips.json) is a separate question. |
| [Selective margin](comparisons/selective-margin.json) | The [13 October review](../docs/preprocessing/uav_hybrid_selective_margin_seed17_results.md) rejected the fixed 0.20 rule at seed 17. |
| [RTMDet](comparisons/rtmdet-five-sources.json) | [Review complete](../docs/preprocessing/uav_rtmdet_split_seed17_results.md). The scientific decision remains pending. |

See the [full preprocessing freeze](yolov8_uav/Y8-UAV-PREPROCESSING-FREEZE-v1/decision.json)
for the family-level inventory.

The [consistency tests](../tests/test_reviewed_decisions.py) check each
indexed verdict against its review text and any final export. When adding a
decision, add a matching verdict phrase to the test. Preserve the earlier
preparation snapshots.

## Reporting future results

Report future aggregate results by condition, seed and evaluation population.
Include class support, macro and weighted F1, balanced accuracy, per-class
precision/recall/F1, and confusion counts where applicable. Retain metrics by
source/event/modality, segmentation measures and calibration when available.
