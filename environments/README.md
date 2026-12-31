# Recorded research environments

For development and tests use the [project metadata](../pyproject.toml) and
the [installation instructions](../README.md#install-and-test). Install the
test and lint extras in a clean virtual environment.

| Historical stage | Dependency record | Intended use |
|---|---|---|
| Geospatial exploration and early CNN | [Original requirements](early-cnn.txt) | Partially pinned inventory for the early work. |
| YOLO | [Training lock](../requirements-yolov8-lock.txt) | Reconstruct the training environment for the registered detector. |
| RTMDet | [Feasibility lock](../requirements-rtmdet-feasibility-lock.txt) | Separate Apple Silicon CPU environment with Python 3.11 and a local MMCV build. |

Keep these environments separate. The YOLO and RTMDet lock files remain
at the repository root because experiment configurations and verification
code use their exact paths. Registered hashes also depend on file contents.
See the [reproduction guide](../docs/reproduction.md#prepare-a-research-run)
before attempting a historical run.
