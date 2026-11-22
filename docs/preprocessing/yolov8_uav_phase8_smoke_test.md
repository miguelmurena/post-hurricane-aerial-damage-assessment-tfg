# YOLOv8 UAV phase-8 technical smoke test

## Status

**Experiment ID:** `Y8-UAV-PHASE8-SMOKE-v1`  
**Date:** 2026-08-09  
**Closed:** 2026-08-10  
**Status:** `COMPLETE — CPU BACKEND APPROVED`  
**Protocol:** `Y8-UAV-PROTOCOL-v1`  
**Dataset:** `Y8-UAV-DATASET-v1`

The original MPS technical test completed successfully, but MPS could not
guarantee bitwise determinism for two backward operations. Miguel therefore
authorized two isolated CPU repeats. Their model losses, evaluation metrics,
and all learned checkpoint tensors match exactly. The conservative CPU runtime
projection is 32.10 minutes for 30 epochs, within the one-hour target. Miguel
approved CPU with automatic mixed precision disabled as the phase-9 backend on
2026-08-10. At the time phase 8 closed, phase 9 remained unstarted and
unauthorized; its later execution is documented separately in
`docs/preprocessing/yolov8_uav_phase9_baseline.md`.

The single-epoch metrics below are integration diagnostics only. They must not
be interpreted as model quality or used to select preprocessing, a checkpoint,
or a confidence threshold.

## Pinned environment

| Component | Pinned value |
|---|---|
| Python | 3.13.2 |
| Ultralytics | 8.4.104 |
| PyTorch | 2.13.0 |
| Torchvision | 0.28.0 |
| Device | Apple M2 MPS |
| Model | YOLOv8n-seg |
| Weight size | 7,071,756 bytes |
| Weight SHA-256 | `a7cd8f929e1903d78a12a48efecab430209f18dc46cb96c3599a5980c63c423c` |

The complete Python dependency set is pinned in
`requirements-yolov8-lock.txt`. Model weights, the virtual environment,
checkpoints, generated subsets, and raw run artifacts remain local and ignored
by Git.

## Technical subset

The deterministic subset was selected from the frozen phase-7 dataset using
source, damage class, and sample ID only:

- 76 training buildings: four from every nonempty source/class cell;
- 39 validation buildings: two from every cell except the documented Idalia
  `destroyed` singleton, which contributes its one available building;
- zero shared sample, building, or split groups;
- zero augmentation;
- zero Hurricane Laura references.

The subset preserves the existing limitation that Idalia has no `destroyed`
training support. No sample was duplicated to make the technical subset look
balanced.

## Alpha-validity adapter

The installed Ultralytics package was not edited. A project-local dataset,
model, trainer, and loss adapter load each `.valid.png` sidecar and apply the
registered UAV-P01 policy:

- segmentation pixels are weighted zero wherever the original alpha is zero;
- box and class losses remain active for every eligible building;
- RGB darkness is never consulted for validity;
- the strict rejection boundary remains `invalid_fraction > 0.50`.

Automated tests prove that invalid prototype pixels receive exactly zero
segmentation gradient and that an all-valid sidecar reproduces Ultralytics'
ordinary mask loss within `1e-7` absolute tolerance.

## Resolved training configuration

- one epoch, 96x96 input, batch 16, seed 17;
- deterministic mode requested;
- early stopping disabled with `patience=0`;
- AdamW selected by Ultralytics `optimizer=auto`, learning rate 0.00125;
- five training batches and three validation batches;
- all color, geometric, mixing, erasing, copy-paste, and multi-scale controls
  set to zero;
- no crop transform is present in the Ultralytics 8.4.104 segmentation
  pipeline;
- `auto_augment` is classification-only and `copy_paste_mode` is inert because
  its probability is zero.

## Technical output

| Check | Result |
|---|---:|
| Train box loss | 1.22457 |
| Train segmentation loss | 7.61073 |
| Train classification loss | 3.45487 |
| Train DFL loss | 1.38101 |
| Validation box loss | 0.78481 |
| Validation segmentation loss | 8.50962 |
| Validation classification loss | 3.41115 |
| Validation DFL loss | 1.03329 |
| Peak sampled process memory | 704,905,216 bytes |
| Peak sampled MPS driver memory | 230,309,888 bytes |

The model also wrote box/mask precision, recall, mAP50, and mAP50-95, plus
`last.pt`, `best.pt`, `epoch0.pt`, resolved arguments, and a loss-comparison
figure. Because phase 8 has only one epoch, the comparison uses paired
train/validation points rather than implying a multi-epoch curve. A separate
explanatory figure plots binary log loss against predicted probability for
true labels 0 and 1, matching the mathematical view requested by Miguel. It
describes the binary classification and mask decisions, not the box or DFL
components, and is not an experimental result. The phase-8 model metrics are
deliberately not interpreted after one epoch.

## Timing and decision gate

After MPS compilation and cache warm-up, training took 3.844 seconds for five
batches and the first validation pass took 1.754 seconds for three batches.
Scaling those batch rates to 2,270 training and 972 validation buildings gives:

- projected full epoch: 144.83 seconds;
- projected 30 epochs: 72.42 minutes;
- expected one-time setup/compilation overhead: approximately 30 seconds.

The estimate is comfortably below the four-hour stop limit but above the
one-hour target. This MPS result led to the controlled CPU audit below; the
approved CPU backend supersedes MPS for phase 9.

## Determinism limitation

PyTorch 2.13.0 reported that `index_put_with_accumulate_mps` and
`scatter_reduce_mps` lack deterministic MPS implementations. The requested
deterministic mode remains enabled, but repeated MPS runs are not guaranteed
to be bitwise identical. Miguel chose to resolve that warning with the
authorized CPU audit below and approved the recommended CPU backend on
2026-08-10.

### Authorized CPU audit

Miguel authorized two identical local CPU repeats on 2026-08-09. Both used the
same 115-building subset, initial weights, seed 17, one epoch, 96x96 input,
batch 16, zero augmentation, and no final-event data. CPU automatic mixed
precision was disabled because it is not applicable to this backend.

The paired comparison found:

- exact equality for every recorded loss and model-quality metric;
- exact equality for all 417 checkpoint tensors and all 3,275,566 tensor
  values in both `best.pt` and `last.pt`;
- identical tensor SHA-256
  `16be9dded771bcbdfacc04bb699b37a66e472ac06e35879553ff120a570983ec`;
- zero maximum absolute tensor difference;
- identical dataset, split, subset, initial weights, and training settings.

The Ultralytics `time` field differed because the first execution included
cold-start work and the second reused warmed operating-system and library
caches. Runtime is intentionally excluded from the mathematical repeatability
decision. The warmed batch-rate projection is 31.65 minutes for 30 epochs;
adding the largest observed one-time overhead gives a conservative total of
32.10 minutes. This estimate remains approximate because it scales the small
technical subset by batch count.

**Final decision:** `KEEP CPU BACKEND`. CPU was exactly repeatable in the
controlled audit and its conservative projection remains below the one-hour
target. Automatic mixed precision remains disabled. This backend approval
closes phase 8 but, following Miguel's explicit instruction, does not start or
authorize phase-9 training.

## Local artifacts

The generated environment, weights, subset, checkpoints, metrics, resolved
configuration, timing report, memory report, and figure are under:

```text
outputs/local_context/yolov8_uav_phase8_smoke/
outputs/local_context/yolov8_uav_phase8_cpu_audit/
```

These directories are ignored by Git and must not be published or committed.
