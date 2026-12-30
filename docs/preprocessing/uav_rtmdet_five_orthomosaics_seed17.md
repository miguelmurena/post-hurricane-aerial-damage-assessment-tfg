# Execution preparation update — 2026-10-18

The native adapter and official four-class pretrained transfer now pass
artificial full-model training/prediction checks. The complete 3,242-building,
five-fold input audit and global YOLO reference pass. Current manual execution
protocol and command: [RTMDet execution](uav_rtmdet_execution_seed17.md).
Scientific decision remains PENDING; no real-data model execution during
preparation. Manual timing and the conditional five-fold block are bounded in
the ignored candidate-state JSON; assistant scientific execution stays closed.
The 2026-10-17 environment/preparation records below are historical snapshots.

# Current environment status — 2026-10-17

**Isolated CPU components installed and verified; scientific decision PENDING.**
Miguel separately authorized software acquisition/installation and artificial
component checks. Those operations are complete. No pretrained checkpoint,
full detector, UAV imagery, real-data timing, scientific training or final-event
access was used. All new execution permissions are closed after completion.

Installed under ignored `outputs/local_context/uav_rtmdet_five_orthomosaics_seed17/environment/`:
portable arm64 Python 3.11.10, PyTorch 2.1.2, torchvision 0.16.2, NumPy 1.26.4,
MMCV 2.1.0, MMEngine 0.10.7 and MMDetection 3.3.0. The original `.venv`, Python
installation and native-model registration were preserved. Direct constraints:
`configs/uav_rtmdet_environment_constraints.txt`; complete 49-distribution version
inventory: `requirements-rtmdet-feasibility-lock.txt`. The latter is not a
platform-independent binary lock: MMCV needs the documented local CPU wheel.

Eight actual artificial checks PASS: PyTorch/NumPy round trip; compiled MMCV
NMS and batched NMS; torchvision NMS; native convolution/BatchNorm forward and
backward; native Dice finite gradients; COCO mask encode/decode; and local
upstream tiny configuration resolution without a download or detector. Six
permission/scope tests PASS; `pip check` reports no broken requirements.
The checker is `scripts/check_uav_rtmdet_environment.py`; its execution permission
is consumed, so re-running the artificial checks requires a new explicit scope.

The published Python and MMCV source hashes were verified. Building required
existing SDK C++ include/sysroot paths and `-Wno-invalid-specialization` for
older PyTorch headers with Apple clang 21. A build-process-only wrapper forced
CPU instead of auto-selecting MPS. No system toolchain or upstream source code
was changed;531 non-generated source files match the official archive. Preserve
these platform-specific build limitations: successful CPU components do not
establish MPS support, full-model correctness, speed or UAV accuracy.

The inspected native recipe uses SyncBN and mean/std normalization in 0–255
units. Their CPU/four-class/alpha-safe adaptation remains unimplemented and must
be validated before use. The new framework/PyTorch versions also mean a future
experiment compares complete adapted systems, not architecture alone under an
identical software implementation. Historical YOLO metrics remain unchanged.

Local receipts, exact commands, logs, downloads, wheel hashes and eight-check
JSON: `outputs/local_context/uav_rtmdet_five_orthomosaics_seed17/environment_setup_20261017/`.
All binaries/build files stay ignored. No data or credentials were added to
versionable paths. Available disk space was checked during installation; the
storage/checkpoint budget must be reviewed before the 150-epoch scientific block.
No unrelated files were removed.

Next: prepare the native four-class/alpha-valid adapter. Any official pretrained
weight acquisition and real-weight compatibility check, actual timing and manual
five-fold training still require their own bounded authorization. The global
comparator stays 0.4235798212 over 3242 held-out buildings/five 4+1 rounds.

The preparation configuration and two original receipts are retained as frozen
pre-installation evidence. Their old source hashes include the earlier version
of this protocol; they are not silently regenerated after this completion note.
The `audit/verify` command and authorization statements below document that
historical stage. Current state and new environment completion receipts govern
continuation; do not use the old verification command as a training launcher.

---

# RTMDet-Ins-Tiny whole-set comparison — seed 17

Prepared 2026-10-17. ID: `UAV-RTMDET-FIVE-ORTHO-R160-S17`.
Scientific decision **PENDING**. Preparation is authorized; installation,
checkpoint acquisition, model checks, timing and scientific execution are not.
Native RTMDet execution remains technically **BLOCKED pending feasibility**.
There is no scientific training launcher for this candidate yet.

## Owner correction and exact comparator

Miguel approved proceeding and explicitly required the **global YOLOv8n macro
F1**, rather than the Kennedy-only result. The reference is **0.4235798212**,
computed from all **3,242 held-out buildings and extra detections** across five
source rounds. It is not the Kennedy score 0.296081 or the equal-source mean
0.38561. Pool predictions first, then calculate four class F1 scores and their
mean; do not average five fold macro F1 values and call that the global result.

Each round trains on four complete orthomosaics and evaluates the fifth:

| Held-out source | Training buildings | Evaluation buildings |
|---|---:|---:|
| Kennedy Green | 2,254 | 988 |
| San Carlos | 2,665 | 577 |
| Ft. Myers | 2,481 | 761 |
| Ida | 2,900 | 342 |
| Idalia | 2,668 | 574 |

Every building is evaluated once by a model that excluded its complete source.
Five RTMDet trainings, 30 epochs each, would total 150 scientific epochs. The
five historical YOLO controls are reused: zero new YOLO training or inference.
A first-fold technical timing cannot establish a global accuracy result or
select whether a source is included based on its quality score.

## Hypothesis and fixed controls

An alternative feature extractor and dynamic instance masks may better represent
damaged roofs and improve four-class recognition while maintaining coverage.
Better COCO mask AP is motivation, not evidence of improved UAV damage F1 or
shorter local training. YOLO already has high building coverage; classification
and severe omissions may remain the limiting problem. Existing overfitting
signals also apply when considering a new model.

Keep original tight crops, zero context, R160, alpha > 0, black invalid RGB,
IGNORE 255 and rejection only when more than 50% of the building polygon is
alpha-invalid. Reuse exact historical Pillow 9 target masks; do not rasterize
again with another Pillow version. No contrast, denoising, shadows, flips,
mosaic, random resizing/cropping, class resampling or loss search.

Proposed execution: CPU/fp32/four threads, batch 16/workers 0, seed 17, fixed final
epoch 30, no early stopping or best-checkpoint selection, confidence 0.50 and
mask-match 0.50. Native loss/optimizer/scheduler, CPU normalization and any SyncBN
conversion must be specified and reviewed before scientific launch. Native RGB
affine normalization is a model adapter; it must not change crop geometry.
No unreviewed upstream augmentation or implicit pretrained-backbone download.

The future adapter must prove four-class pretrained transfer, RGB-only prediction,
alpha-masked native instance losses including Dice numerator/denominator,
zero invalid-pixel gradients, all-valid equivalence, correct assignment/loader
pairing and prediction conversion into the existing evaluator. No claim is made
that this adapter is already implemented or compatible.

## Cost and acceptance

Primary requested comparison: pooled macro F1 must exceed **0.4235798212**.
Preserve the existing safety criteria: combined severe recall must improve over
**0.6406869221**, severe misses must not exceed **272**, equal-source macro F1
must not fall by more than 0.01, and supported major/destroyed source/class cells
(n>=20) must not lose more than 0.05 recall. Idalia has just one destroyed case;
report it descriptively. Report all false alerts; the YOLO baseline has 597.
A macro F1 improvement alone does not satisfy the severe-damage safeguards.
The MobileNet hybrid's0.51657 remains an additional classification comparator;
surpassing YOLO does not automatically establish the best existing system.

Measure matched CPU training work before committing to the scientific block.
The proposed accepted time budget is at most 1.5 times YOLO's corresponding
duration. Historical five-fold training was 16,051.51 s (~4 h 27 min), giving a
prospective training budget 24,077.26 s (~6 h 41 min), excluding final inference.
This is an acceptance budget, not a forecast or a mid-run stopping rule.
Warm-up, backward/optimizer, validation, checkpoints, final inference and memory
must be recorded separately under aligned conditions. No NVIDIA inference
benchmark or forward-operation count proves local Mac training time.

Report macro/weighted F1, balanced accuracy, class precision/recall/F1, confusion,
severe recall/FN/false alerts, calibration where viable, historical mean/foreground/
per-class IoU, Dice, coverage and missed-building rate, by source/event/UAS.
Use the same representative samples and preserve raw predicted masks. No automatic
KEEP from one seed. Further seeds require separate authorization.

## Isolated dependency feasibility and consent

Local metadata inspection found Python 3.13.2, PyTorch 2.13.0 and torchvision 0.28.0
in the arm64 project environment, with no MMCV/MMEngine/MMDetection installed.
No Python 3.10–3.12 executable was found in the inspected PATH or the framework
version directory. This is a scoped inventory, not a whole-disk absence claim.

Proposed isolated stack: arm64 Python 3.11, PyTorch 2.1.2, torchvision 0.16.2,
NumPy 1.26.4, MMCV 2.1.0, MMEngine 0.10.7 and MMDetection 3.3.0, plus their runtime
and compilation dependencies. These are **direct constraints, not a verified
full dependency lock**. Resolve and record every installed version before use.
Install only under the ignored candidate environment, preserving `.venv` and
the existing Python/system environments. A separate native Python runtime is
needed; do not repurpose the system's x86_64 Python or replace project packages.

MMDetection 3.3.0 requires MMCV<2.2.0; the latest MMCV is not interchangeable.
Full MMCV CPU operators must be built and tested; `mmcv-lite` is insufficient.
Upstream provides an Apple Silicon/macOS build path, but actual success here
remains unverified. Proposed MMCV 2.1.0 source SHA256:
`d387bcab66b467479b6660310e23746cfc79c6e57acf04094680adb499a5cd3f`.

Next separate consent: download/install this isolated runtime and dependencies,
compile CPU operators and check them using artificial tensors only. This scope
would not acquire pretrained weights, read UAV imagery, time real UAV training
or start scientific runs. Weight hash/terms and acquisition, actual model/alpha
compatibility, timing, and manual scientific launch remain subsequent explicit
gates. A failed installation is reviewed; no automatic environment replacement,
alternative model, backend change, retry or new seed.

Sources: [MMDetection version constraints](https://github.com/open-mmlab/mmdetection/blob/v3.3.0/mmdet/__init__.py),
[official tiny configuration](https://github.com/open-mmlab/mmdetection/blob/v3.3.0/configs/rtmdet/rtmdet-ins_tiny_8xb32-300e_coco.py),
[MMCV macOS compilation](https://mmcv.readthedocs.io/en/latest/get_started/build.html#build-on-macos),
[official PyTorch previous versions](https://pytorch.org/get-started/previous-versions/).

## Offline preparation and limits

Configuration: `configs/uav_rtmdet_five_orthomosaics_seed17.json`. The audit uses
only pinned metadata and previously reviewed reference metrics, without importing
ML frameworks, opening imagery or loading models. It checks the five source
populations, group isolation, unique held-out coverage, frozen input flags and
global reference arithmetic. All generated receipts stay ignored/local.

Read-only verification after preparation:

```bash
cd /path/to/research-workspace
.venv/bin/python -m scripts.prepare_uav_rtmdet_five_orthomosaics verify
```

Expected: `Preparación verificada: 5 ortomosaicos, 3.242 edificios; YOLO macro F1
global 0.42358`, followed by a reminder that no model was installed or executed.
This is not a training command. `audit` creates the two initial ignored receipts;
existing differing receipts are preserved and cause refusal instead of overwrite.

Known building/source/group/hash boundaries are checked; unavailable flight,
sequence and perceptual links remain limitations. No new duplicate search,
target-mask pixel audit or model visual audit is claimed. Five known development
sources, three from Ian, do not establish uniformly unseen-event generalization.
Repeated development use, annotation-centered inputs, one seed and unknown
pretraining overlap limit conclusions. Hurricane Laura stays sealed throughout.

The prior completed selective-margin decision and historical native-model
registrations are preserved. This new scope corrects the former proposal's
Kennedy-first scientific comparison; Kennedy may be a technical timing source
only. No installation/download/training, Git mutation, publication or deployment
was performed in preparation.
