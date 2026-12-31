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

## Install and test

The installation and test command were verified on macOS with Python 3.12 and 3.13.
The package requires Python 3.12 or later. From a fresh checkout, run these
commands in the repository root with a POSIX shell.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -e ".[test]"
.venv/bin/python -m pytest -q
```

On Windows x64, use PowerShell in a short checkout path such as `C:\src\tfg`.
Use UTF-8 for the session so existing manifests and logs retain their encoding.

```powershell
$env:PYTHONUTF8 = "1"
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m uavdamage.launch --help
```

Use `-m uavdamage.launch NAME` in place of `bash scripts/NAME.sh`, with
the same arguments. For example, `-m uavdamage.launch run_uav_hybrid_single --help`
shows the driver's options. Launchers marked `*` in the list start execution
automatically, just like their shell counterparts. No launcher installs packages
or changes branches. Keep the computer awake during a run.

The Windows implementation uses nonblocking file locks and reports peak working
set size in bytes. For datasets, enable symbolic links or keep source and output
on the same NTFS volume so hard links can be used. The M10 M2 transfer script
and the native RTMDet protocol still require their registered Apple Silicon
environments. See the [Python checks](https://github.com/miguelmurena/post-hurricane-aerial-damage-assessment-tfg/actions/workflows/ci.yml) for platform-specific test results.

The test command runs the checks that can use repository configuration and
small artificial inputs. A successful run ends with a count of passed tests.
Audits that require archived experiment files or a local vendor directory are
reported as skipped. With the original local files available, use
`.venv/bin/python -m pytest --local-evidence` to include those audits. The
native RTMDet adapter and two-session equivalence tests use the separate
[RTMDet environment](docs/preprocessing/uav_rtmdet_five_orthomosaics_seed17.md).

`pyproject.toml` defines the current installation. The [historical environment index](environments/README.md) lists the separate
dependency records for older tools and experiments. Run experiment commands from a checkout
with its matching configuration and local inputs.

## Development checks

With the virtual environment active, run the same checks as
[GitHub Actions](.github/workflows/ci.yml) from the checkout root.

```console
python -m pip install -e ".[test,lint]"
python -m pip check
python -m ruff check .
python scripts/check_research_snapshot.py
python -m pytest -q
```

Pushes and pull requests run on macOS, Windows and Ubuntu with Python 3.12. The workflow uses
the portable tests and needs no research data or credentials. Ruff checks
imports, undefined names, unused variables, whitespace, the 120-character line limit and console logging.
Review automatic fixes before committing. Some drivers re-export names
that are used by other modules.

For command messages use `get_logger(__name__)` from
[`uavdamage._logging`](uavdamage/_logging.py). Use `info` for progress,
`warning` for recoverable problems and `error` for failures. The
`uavdamage.console` logger defaults to INFO and leaves the root logger alone.
The console preserves message text without prefixes so JSON stays parseable.
Use `extra={"stderr": True}` for diagnostics that belong on standard error
and `extra={"flush": True}` for live progress.

## Code layout

[Follow a fold from configuration to report](docs/code-guide.md) for a worked
example with the corresponding tests. Start in [uavdamage](uavdamage/). Use the
folder matching the task, then search for the experiment or model name.

| Task | Where to look |
|---|---|
| Prepare manifests, crops, datasets and splits | [data](uavdamage/data/) |
| Check alpha masks, crop validity, split isolation and the final event | [validity](uavdamage/validity/) |
| Compare preprocessing and classification methods | [preprocessing](uavdamage/experiments/preprocessing/) and [classification](uavdamage/experiments/classification/) |
| Run YOLO baselines and sampling studies | [yolo](uavdamage/experiments/yolo/) |
| Inspect YOLO treatments and confirmations | [phase11](uavdamage/experiments/yolo/phase11/), [confirmation](uavdamage/experiments/yolo/confirmation/), [orthomosaic](uavdamage/experiments/yolo/orthomosaic/) |
| Study hybrid models or RTMDet | [hybrid](uavdamage/experiments/hybrid/) and [rtmdet](uavdamage/experiments/rtmdet/) |
| Compute metrics, analyze errors and produce reports | [reporting](uavdamage/reporting/) |
| Revisit earlier satellite segmentation | [legacy_satellite](uavdamage/legacy_satellite/) |

Use the qualified name in new code, for example
`from uavdamage.validity.uav_alpha_validity import should_reject_crop`.
To inspect command options without processing a dataset, run

```bash
.venv/bin/python -m uavdamage.data.build_uav_cross_event_folds --help
```

[Scripts](scripts/) keeps the shell launchers and compatibility entry points.
The original file commands and `python -m scripts.NAME` delegate to the
package. Import-only aliases live in [scripts/_aliases](scripts/_aliases/).
Previous top-level imports from `uavdamage` are also supported. Add new
implementations and tests using the functional subpackages. Historical
documents retain the paths used at the time of each experiment.

### Shared experiment code

| Experiment | Shared implementation | What stays specific to each command |
|---|---|---|
| R160 flips, shadows, flips with brightness and bootstrap | [Progress and time limits](uavdamage/experiments/yolo/orthomosaic/orthomosaic_pilot.py), [input checks and evaluation](uavdamage/experiments/yolo/orthomosaic/orthomosaic_runtime.py), [reports](uavdamage/reporting/orthomosaic_report.py) | Transform profiles, sampling, comparisons and review permissions |
| Ordinary sampling and paired seed 29 | [Trainer and sample order checks](uavdamage/experiments/yolo/orthomosaic/orthomosaic_trainer.py) | Control treatment, seed and image checks |
| Shadow preparation and confirmation | [Shadow audit](uavdamage/experiments/yolo/orthomosaic/shadow_audit.py) | Frozen transform and replication seeds |
| Advisor experiments | [Timing](uavdamage/experiments/yolo/confirmation/advisor_timing.py) and [scientific runs](uavdamage/experiments/yolo/confirmation/advisor_experiment.py) | Candidate evidence, allowed seeds and status updates |
| B00, R160 and flips with seeds 59 and 71 | [Single-run confirmation](uavdamage/experiments/yolo/confirmation/seed_confirmation.py) | Prerequisites, paired controls and final aggregation |
| YOLO and MobileNet predictions | [Cached evaluation](uavdamage/experiments/hybrid/hybrid_evaluation.py) | Severe union and selective margin rules |

Historical registrations identify the original files by hash. Checks against
those registrations will reject the revised files. Preserve the originals
and their registrations when auditing past results. A future authorized run
needs a separate registration covering its entry points and shared dependencies.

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
