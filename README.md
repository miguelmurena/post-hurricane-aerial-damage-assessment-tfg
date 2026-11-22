# Post-Hurricane Aerial Damage Assessment

Undergraduate research on estimating damage to individual buildings from aerial
imagery after hurricanes. The current focus is UAV imagery. Earlier satellite
segmentation and data-quality studies provide the baseline for the UAV work.

The development studies answer two questions. Which preprocessing decisions
preserve the evidence needed to classify a building? When a model improves
overall classification, does it also miss fewer severely damaged buildings?

## Where to start

| Read this | What it contains |
|---|---|
| [Experiments and results](docs/experiments.md) | Studies, outcomes and limitations, with links to individual runs and data tables |
| [Aggregate reports](reports/README.md) | Numerical results by condition, seed, class, source and event where available |
| [UAV decision registry](UAV_PREPROCESSING_EXPERIMENTS.md) | Detailed preprocessing decisions and dated run history |
| [Reproduction guide](docs/reproduction.md) | Offline checks, a CUDA check and the inputs needed for a research run |

## Findings so far

- **Image validity.** The retained UAV policy uses the alpha band. A crop is
  rejected only when more than half of the building polygon is alpha-invalid.
  Dark RGB pixels alone were an unreliable missing-data signal.
  [Validity study](docs/preprocessing/uav_missing_data_validation.md)
- **Input resolution.** In a paired five-seed YOLOv8 comparison within known
  sources, 160px improved mean equal-source macro F1 by 0.04617 over 96px
  (paired 95% interval 0.02491 to 0.06743). The exact H/V-flip recipe did not
  meet its confirmation rule in the same protocol.
  [Five-seed confirmation](docs/preprocessing/yolov8_uav_r160_flips_five_seed_confirmation.md)
- **Performance on held-out orthomosaics.** Over 3,242 development buildings
  and five held-out-source rounds at seed 17, the YOLO–MobileNet hybrid and
  RTMDet improved pooled macro F1 relative to YOLOv8, while both recognized a
  smaller fraction of severe cases. YOLOv8 remains the reference for these
  comparisons.
  [Hybrid results](docs/preprocessing/uav_hybrid_five_orthomosaics_seed17_results.md)
  [RTMDet results](docs/preprocessing/uav_rtmdet_split_seed17_results.md)

## Status as of November 22, 2026

The latest reviewed model comparison is the October 21 RTMDet study. Its
scientific decision is pending. The source-held-out development population spans
five orthomosaics from Ian, Ida and Idalia, with three sources from Ian.
Hurricane Laura is reserved for final evaluation. The annotation-quality review
and any training comparison based on it are future work.

For a check that requires only Python and synthetic test records, run
`python3 scripts/check_research_snapshot.py` from the repository root.

This repository credits the
[original research collaboration](https://github.com/rayar93/post-hurricane-aerial-damage-assessment).
CRASAR-U-DROIDs is the main dataset. The shared evidence consists of code,
protocols and aggregate measurements. Source data and third-party weights
require access through their respective providers.
