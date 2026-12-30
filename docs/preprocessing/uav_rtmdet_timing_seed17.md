# RTMDet-Ins-Tiny CPU timing review — 2026-10-18

**Technical decision: BLOCKED by the registered CPU time budget. Scientific
quality decision: PENDING.** The owner launched the prepared command; the
cost gate stopped before the five scientific trainings. The PyTorch storage
and meshgrid deprecation warnings did not cause the stop.

| Quantity | Measured or projected value |
|---|---:|
| Technical first-fold training | 2,254 samples, 141 optimizer steps, 181.7505 s |
| Technical validation-loss pass | 988 samples, zero optimizer steps, 25.5816 s |
| Technical checkpoint save | 0.4895 s |
| Historical five-fold YOLO training time | 16,051.5054 s / 4.45875 h |
| Registered ceiling, 1.5 times YOLO | 24,077.2581 s / 6.68813 h |
| Projected five-fold RTMDet training/validation | 33,978.9549 s / 9.43860 h |
| RTMDet projection / historical YOLO | 2.11687 |

The projection exceeds the ceiling by 41.12%. Both the ceiling and projection
exclude final scientific inference; the projection is an estimate from one
technical epoch and can vary with hardware load. The measured technical block
took approximately 3m28 s, excluding startup and preflight verification.

Review independently recomputed the five-fold projection from the frozen fold
sizes and measured batch costs, checked the exact 1.5 ratio, verified all 34
registered source hashes, and confirmed there is no scientific output directory
or completion record. No additional model execution was needed for this review.
The technical checkpoint is preserved and cannot initialize a scientific fold.

The global YOLO macro F1 comparator remains 0.42357982120034654 across 3,242
buildings. There is no RTMDet scientific macro F1, severe-class quality result,
minority-class effect or comparative visual result from this technical epoch.
The timing outcome cannot establish whether RTMDet would improve accuracy.
Laura remains sealed; no split, alpha, threshold, epoch or scientific loss
decision changed.

The existing launch is closed: timing consumed, scientific scope unused/closed.
Do not relaunch the old command to repeat timing or bypass the ceiling. A larger
budget, different execution recipe/backend, retry, model or seed requires a new
bounded decision from Miguel. Reducing epochs or input size just to pass this
gate would change the registered comparison and is not an automatic remedy.

The original configuration, source registration, preparation receipts and timing
receipt remain unchanged under ignored `outputs/local_context/`. This review
updates README, the formal UAV registry, and ignored plan/workflow/state. It
adds no datasets, weights, private data or credentials to versionable paths.
No Git-state, remote, installation, download or publication action was taken.

Evidence: ignored `execution_20261018/timing/receipt.json` and `status.json`
under `outputs/local_context/uav_rtmdet_five_orthomosaics_seed17/`.
