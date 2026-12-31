# Reading the UAV code

Start with one question. How does a building enter validation exactly once
when a study holds out whole orthomosaics? The following route follows the
split into a seed-17 comparison. You can read the code and run the small
tests without downloading imagery or launching training.

## Trace one study

1. **Find the contract.** The [split configuration](../configs/yolov8_uav_orthomosaic_looo.json)
   names the input manifests, their expected hashes, the final-event seal
   and the expected 3,242 rows. Its status describes split preparation.
   Read the [protocol](preprocessing/yolov8_uav_orthomosaic_looo.md) for the
   reason entire sources must stay together.
2. **Trace the rows.** Start at `build_and_audit` in the
   [fold builder](../uavdamage/data/build_and_audit_yolov8_uav_orthomosaic_looo.py).
   Follow `_audit_source_rows`, `_audit_folds` and `_assess_fold_coverage`.
   Inspect [the fold tests](../tests/test_yolov8_uav_orthomosaic_looo.py)
   alongside the code. Four sources supply training rows and the fifth supplies
   validation rows. The validation source changes in each fold.
3. **Check the boundaries.** The [alpha rule](../uavdamage/validity/uav_alpha_validity.py)
   decides whether to keep a crop. The [event seal](../uavdamage/validity/validate_yolov8_uav_final_event_seal.py)
   protects the reserved hurricane. A valid crop can still be ineligible for
   development because of its event.
4. **Follow a candidate.** Open the [flips driver](../uavdamage/experiments/yolo/orthomosaic/run_yolov8_uav_orthomosaic_flips_seed17.py).
   The [pilot](../uavdamage/experiments/yolo/orthomosaic/orthomosaic_pilot.py)
   coordinates stages and supervises the worker. The [runtime](../uavdamage/experiments/yolo/orthomosaic/orthomosaic_runtime.py)
   checks prerequisites and training records. The [trainer](../uavdamage/experiments/yolo/orthomosaic/orthomosaic_trainer.py)
   handles sampling and the loader audit.
5. **Read the outcome.** Compare `selected_comparison` in the
   [reporting code](../uavdamage/reporting/orthomosaic_report.py) with the
   [aggregate export](../reports/comparisons/strict-source-flips.json)
   and the [study record](preprocessing/yolov8_uav_orthomosaic_flips_seed17.md).
   Pooling combines predictions across folds before scoring. An equal-source
   mean gives each source the same weight. Compare like with like.

With the [test environment](../README.md#install-and-test) active, run these checks
from the repository root.

```console
python -m pytest -q tests/test_uav_alpha_validity.py tests/test_yolov8_uav_final_event_seal.py tests/test_yolov8_uav_orthomosaic_looo.py
```

## Where to look next

| Directory | Responsibility |
|---|---|
| [configs](../configs/) | Registered parameters, input references and execution constraints. A preparation status can predate a reviewed result. |
| [scripts](../scripts/) | Shell launchers and compatibility entry points. Follow their target into the package for the implementation. |
| [uavdamage](../uavdamage/) | Python package. [Paths](../uavdamage/_paths.py), [OS support](../uavdamage/_platform.py) and the [portable launcher](../uavdamage/launch.py) support the drivers. |
| [data](../uavdamage/data/) and [validity](../uavdamage/validity/) | Build crops, manifests and targets, then check eligibility and isolation. |
| [experiments](../uavdamage/experiments/) | [Shared file utilities](../uavdamage/experiments/experiment_files.py), [preprocessing](../uavdamage/experiments/preprocessing/), [classifiers](../uavdamage/experiments/classification/), [hybrids](../uavdamage/experiments/hybrid/) and [RTMDet](../uavdamage/experiments/rtmdet/). |
| [YOLO](../uavdamage/experiments/yolo/) | Baselines, [candidate studies](../uavdamage/experiments/yolo/phase11/), [multi-seed confirmation](../uavdamage/experiments/yolo/confirmation/) and [whole-source comparisons](../uavdamage/experiments/yolo/orthomosaic/). |
| [reporting](../uavdamage/reporting/) and [reports](../reports/) | Metric and audit implementations, then shareable aggregate results. [Reviewed decisions](../reports/decisions.json) distinguish earlier snapshots from later conclusions. |
| [tests](../tests/) | Small fixtures, regression checks and optional local evidence audits. |
| [docs](./) | [Study index](experiments.md), individual protocols, reviews and [reproduction instructions](reproduction.md). |
| [legacy_satellite](../uavdamage/legacy_satellite/) | Earlier satellite segmentation work, separate from the UAV drivers. |

Local manifests, checkpoints and per-building predictions may live under
`outputs/local_context/`. A fresh checkout contains aggregate reports. It
does not include the local files needed to replay every experiment.

## Maintaining experiment interfaces

Some older experiment functions accept the keyword `c`. Their bodies use
`config` or `experiment_config` to distinguish the experiment settings from
fold-specific settings. Keep the existing keyword available to older callers.
Use descriptive parameter names directly in new functions.
