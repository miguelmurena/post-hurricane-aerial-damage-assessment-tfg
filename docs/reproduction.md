# Reproduction guide

## Verify the research checkout

Use Python 3.12 or newer. Follow the [installation instructions](../README.md#install-and-test)
and run the following commands from the repository root in that environment.

```bash
.venv/bin/python scripts/check_research_snapshot.py
```

The five modules check protocol constraints, group-isolated splits, final-event
exclusion using synthetic records, cross-event fold construction and alert
ranking at matched workload. The command should finish with
`All five data-free test modules passed.`

If NumPy and Pillow are already installed in the active environment, also run
the synthetic alpha-validity tests.

```bash
.venv/bin/python -m unittest discover -s tests -p test_uav_alpha_validity.py -v
```

These tests check preprocessing and evaluation safeguards without using project
imagery, trained weights or the reserved event.

## Check an NVIDIA GPU

Run this in the Python environment intended for the experiment, with a
CUDA-enabled PyTorch build already installed. It runs a small tensor operation
and prints the GPU name.

```bash
python3 - <<'PY'
import torch

if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable in this Python environment.")

x = torch.ones(16, device="cuda")
if (x + x).sum().item() != 32:
    raise SystemExit("The CUDA tensor check failed.")

print(f"CUDA smoke test passed on {torch.cuda.get_device_name(0)}")
PY
```

## Prepare a research run

1. Choose one completed protocol or a separately defined new comparison from
   the [experiment index](experiments.md). Record its configuration, weights
   provenance, seed, training reference, evaluation split and fixed endpoint.
2. Use the dependency set for that stage. The [early geospatial/CNN requirements](../environments/early-cnn.txt),
   [YOLO environment](../requirements-yolov8-lock.txt) and
   [RTMDet environment](../requirements-rtmdet-feasibility-lock.txt) record
   different research environments. Prepare them separately.
3. Obtain the permitted development imagery, annotations and model weights
   through their owners and verify the split and artifact provenance for the
   selected protocol. Historical runners may require specific manifests, masks,
   prior checkpoints or hash and scope checks from the original workspace.
4. Recheck group isolation, alpha validity and data boundaries before training.
   For the strict source holdouts, preserve the recorded endpoint and confidence
   threshold. Document GPU or dependency differences and compare the same
   population and metric definitions.
5. Save an aggregate result table, confusion matrix, timings and the outcome of
   the protocol checks. The [reports guide](../reports/README.md) identifies
   what can be shared here.

The snapshot's data-free tests and the CUDA check serve different purposes.
The historical model scores depend on the complete research inputs and
environment. No clean GPU training run was performed to prepare this repository.
Hurricane Laura is isolated for final evaluation. The project's development
partitions, including the Idalia override, differ from the publisher's
official benchmark split. The [registered data boundary](preprocessing/uav_cross_event_validation_protocol.md)
and [decision registry](../UAV_PREPROCESSING_EXPERIMENTS.md) give the details.

Historical reports may refer to local file paths, approved execution windows
and artifacts from the original experiments. They document the research record.
Included comparison tables contain aggregate fields from reviewed outputs and
complement the reports when original artifacts are kept local.
