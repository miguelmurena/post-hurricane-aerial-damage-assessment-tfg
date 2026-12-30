# Experiments and results

Use this index to find each study and the evidence that supports its outcome.
The [decision registry](../UAV_PREPROCESSING_EXPERIMENTS.md) preserves the
definitions, dated amendments and [run log](../UAV_PREPROCESSING_EXPERIMENTS.md#experiment-run-log).
Individual reports contain the reference configuration, population, seeds,
metrics and limitations. [Numerical tables](../reports/README.md)

See the [current reference and open questions](../UAV_PREPROCESSING_EXPERIMENTS.md#current-decisions-at-a-glance)
and [reviewed decisions](../reports/decisions.json) when an early audit still says `PENDING`.

**Completed** describes execution. A completed experiment can have a **pending**
scientific decision. A feasibility check or a prepared study can inform the
protocol without supplying a training result. A result copied from an identical
control is recorded as reuse with zero new epochs.

## Data quality and satellite studies

| Study | Evidence and outcome | Record |
|---|---|---|
| Hurricane Dorian video pHash pilot | Completed. In 1,800 frames, 99.50% of adjacent pairs were candidates at Hamming distance ≤6. This is a video-segment estimate. | [Method](phash_methodology.md), [threshold results](phash_initial_results.md) |
| Initial CRASAR-U-DROIDs inventory and annotation sample | Completed. Established the imagery, class labels and building/view identifiers available for study. | [Inventory and counts](crasar_inspection_summary.md) |
| Redundancy across UAS, satellite and crewed aerial imagery | Completed. The 52 analyzed UAS annotation files contained 21,642 unique buildings with one record each. The satellite and crewed samples contain repeated building IDs and disagreements in labels. | [Cross-source audit](crasar_cross_source_redundancy_summary.md), [building-level pHash plan](building_level_phash_plan.md) |
| GeoTIFF inspection, footprint crops and quality filtering | Completed technical studies. Checked raster metadata, imagery/annotation pairing, crop extraction and crop-quality criteria. | [Single-file inspection](geotiff_single_file_inspection_notes.md), [pipeline and crop results](crasar_hurricane_geotiff_pipeline_summary.md), [data representation](georeferenced_vs_non_georeferenced_data.md) |
| Satellite dataset and first U-Net training | Completed single-source baseline. Grouped building-level 70/15/15 split, training-only augmentation and a one-epoch smoke test. | [Dataset run](segmentation_dataset_initial_run_summary.md), [smoke test](unet_baseline_smoke_test_summary.md), [preprocessing protocol](segmentation_preprocessing_pipeline_plan.md) |
| Satellite U-Net losses and balanced sampler | Completed. Weighted cross entropy at 15 epochs gave foreground mIoU 0.2922. The balanced sampler improved the major class from zero IoU to 0.0895 while foreground mIoU fell to 0.2516. | [Loss comparison](loss_function_comparison_initial_results.md), [stage results](segmentation_stage_conclusion.md) |

## UAV validity, geometry and early classifier experiments

| Study | Evidence and outcome | Record |
|---|---|---|
| UAV-P00 and P01 · dark-pixel heuristic and alpha validity | Completed. Reject RGB darkness as a missing-data rule. Keep alpha validity, black fill, target ignore value 255 and the strict greater-than-50% alpha-invalid building rule. | [Evidence and materialization](preprocessing/uav_missing_data_validation.md), [metrics](../reports/preprocessing/uav_missing_data/) |
| UAV-P02 and P03 · early enhancement and denoising | Completed preliminary checks. Global auto-contrast and median 3×3 denoising were rejected. Later paired YOLO repetitions are listed below. | [Auto-contrast](../UAV_PREPROCESSING_EXPERIMENTS.md#uav-p02--global-auto-contrast), [median](../UAV_PREPROCESSING_EXPERIMENTS.md#uav-p03--median-33-denoising) |
| UAV-P04 · building region and context | Completed exploration, classifier comparison and 15-run confirmation. The tight 0% context margin was retained. | [Exploration](preprocessing/uav_p04_roi_context_exploration.md), [confirmation](preprocessing/uav_p04_professor_summary.md), [screen](../reports/preprocessing/uav_p04_classifier/), [tie-break](../reports/preprocessing/uav_p04_tiebreak/) |
| UAV-P05 · polygon alignment and buffer | Completed geometry and classifier comparisons. Retain the original polygon. The broader alignment oracle remains limited by data coverage. | [Study](preprocessing/uav_p05_polygon_alignment_buffer.md), [metrics](../reports/preprocessing/uav_p05_polygon_alignment/) |
| UAV-P06 · resolution, geometry and interpolation | Completed geometry, feasibility and size screens for the small CNN. 96×96 padded bilinear was retained for that classifier. | [Study](preprocessing/uav_p06_input_resolution.md), [metrics](../reports/preprocessing/uav_p06_input_resolution/) |
| UAV-A01 · flips and rotation | Completed early classifier screen. Continuous rotations removed building evidence and exact symmetries failed to improve the classifier reliably. | [Study](preprocessing/uav_a01_geometric_augmentation.md), [metrics](../reports/preprocessing/uav_a01_geometric_augmentation/) |
| UAV-A02 · brightness, contrast, gamma and saturation | Completed screen and five-seed confirmation. A macro-F1 improvement came with lower destroyed-class recall. Retain no photometric change for this protocol. | [Study](preprocessing/uav_a02_photometric_augmentation.md), [metrics](../reports/preprocessing/uav_a02_photometric_augmentation/) |
| UAV-A03 · translation and crop jitter | Completed geometry and three-seed classifier comparison. Large shifts removed building evidence and small shifts lacked a stable cross-source benefit. | [Study](preprocessing/uav_a03_translation_augmentation.md), [metrics](../reports/preprocessing/uav_a03_translation_augmentation/) |
| UAV-A04 · zoom and resolution degradation | Completed geometry and three-seed classifier comparison. Large zooms clipped evidence, degradation lowered mean macro F1 and small zoom did not provide stable transfer. | [Study](preprocessing/uav_a04_zoom_resolution_augmentation.md), [metrics](../reports/preprocessing/uav_a04_zoom_resolution_augmentation/) |
| UAV-XE-01 · cross-event protocol and manifest expansion | Prepared and audited Ian–Ida–Idalia diagnostic folds. Two destroyed cases in Idalia were below the protocol's minimum. Decision needs full data before drawing the planned preprocessing conclusion. | [Protocol and findings](preprocessing/uav_cross_event_validation_protocol.md), [manifest checks](preprocessing/uav_development_manifest_validation.md) |

## YOLO development with training and validation inside known sources

This series pairs variants on the registered development split. Different
buildings from a source could appear in both roles. This design can support
within-source comparisons. Source- and event-held-out claims require their own
evaluation.

| Study | Evidence and outcome | Record |
|---|---|---|
| Master manifest, split, final-event barrier and dataset | Completed technical audits. 3,367 annotation rows were inventoried. The detector's effective within-source development set used 3,242 buildings. A final-event guard was implemented. | [Protocol](preprocessing/yolov8_uav_protocol.md), [inventory](preprocessing/yolov8_uav_master_manifest.md), [split](preprocessing/yolov8_uav_split.md), [freeze](preprocessing/yolov8_uav_split_freeze.md), [dataset](preprocessing/yolov8_uav_dataset.md) |
| Phase 8 · validity-aware smoke test | Completed integration and CPU repeatability test. CPU was retained for the baseline. | [Test results](preprocessing/yolov8_uav_phase8_smoke_test.md) |
| Phase 9 · B00 ordinary 96px reference | Completed 30-epoch reference. The registered selection used epoch 24 and confidence 0.60 on that development protocol. Later strict folds used fixed epoch 30 and confidence 0.50. | [Baseline](preprocessing/yolov8_uav_phase9_baseline.md), [run metrics](../reports/yolov8_uav/Y8-UAV-B00/) |
| Phase 10 · R160 and M10 resolution/context screen | Completed three paired seeds (17, 29, 43). Resolution alone was the provisional basis for later comparisons. | [Screen preparation](preprocessing/yolov8_uav_phase10_pretraining_audit.md), [resolution](preprocessing/yolov8_uav_phase10_r160_screen.md), [margin](preprocessing/yolov8_uav_phase10_m10_screen.md), [conclusion](preprocessing/yolov8_uav_phase10_multiseed_conclusion.md) |
| Phase 11 registry amendment and preparation | Completed inventory, parameter/geometry checks and loader integration. The registry's 67 rows include controls, reused evidence, preparations and unrun variants. | [Registry matrix](preprocessing/yolov8_uav_phase11_registry_preparation.md), [pretraining audit](preprocessing/yolov8_uav_phase11_pretraining_audit.md), [parameters](preprocessing/yolov8_uav_phase11_parameter_proposals.md), [implementation](preprocessing/yolov8_uav_phase11_frozen_implementation.md) |
| P02 · global auto-contrast | Completed YOLO seed-17 comparison with B00. The registry retains rejection and gives the paired metrics. | [Study](preprocessing/yolov8_uav_phase11_p02_autocontrast.md), [metrics](../reports/yolov8_uav/Y8-UAV-P02-AUTOCONTRAST/) |
| P03 · median 3×3 | Completed seed 17. Inconclusive at that scope and lower major-damage recall. Closed with median excluded. | [Study](preprocessing/yolov8_uav_phase11_p03_median3.md), [metrics](../reports/yolov8_uav/Y8-UAV-P03-MEDIAN3/) |
| P04 · exact building mask and context margins | Completed mask comparison, M10 evidence reuse and M10/R160 and M12.5/R160 combined runs. Masking was closed and the combined candidates were not selected. | [Mask](preprocessing/yolov8_uav_phase11_p04_mask.md), [M10/R160](preprocessing/yolov8_uav_phase11_p06_combo_m10_r160.md), [M12.5/R160 runs](../reports/yolov8_uav/Y8-UAV-COMBO-M125-R160/) |
| P06 · R256 | Completed three-seed comparison. The incremental gain over R160 was mixed and did not justify selection. | [Study](preprocessing/yolov8_uav_phase11_p06_r256.md), [metrics](../reports/yolov8_uav/Y8-UAV-P06-R256/) |
| P07 · direct resize and 3cm GSD rendering | Direct resize reused the B00 evidence. The later no-training audit found no change in physical scale under the R160 fit. The intermediate rendering was rejected as redundant. | [Control reuse](preprocessing/yolov8_uav_phase11_p07_direct.md), [GSD audit](preprocessing/yolov8_uav_p07_gsd03_r160_audit.md) |
| P08 · RGB normalization | Native RGB/255 was retained by control equivalence. Further normalization variants were closed in scope. | [Equivalence and scope](preprocessing/yolov8_uav_phase11_p08_rgb255.md) |
| P09 · attenuated building exterior | Completed seed 17 and reporting recovery. Inconclusive scientific result with a major-recall loss. Attenuation was excluded from the reference pipeline. | [Study](preprocessing/yolov8_uav_phase11_p09_attenuated.md), [metrics](../reports/yolov8_uav/Y8-UAV-P09-ATTENUATED/) |
| Overnight R160 · A03 adaptive crop, A05 shadows, A06 class/source sampling | Completed three distinct seed-17 pilots. The owner applied the registry rule to A06. Its evidence was inconclusive and the pipeline excluded it. A03 was rejected and A05 remained inconclusive. | [Results and criteria](preprocessing/yolov8_uav_overnight_r160.md), [crop](../reports/yolov8_uav/Y8-UAV-A03-CROP90-R160/), [shadow](../reports/yolov8_uav/Y8-UAV-A05-SHADOW10-25-R160/), [sampling](../reports/yolov8_uav/Y8-UAV-A06-BALANCED-R160/) |
| Additional R160 rotations and Gaussian noise | ROT3 completed three seeds and closed inconclusive. Gaussian noise completed seed 17 with large deterioration and was excluded operationally. | [Study](preprocessing/yolov8_uav_advisor_augmentations.md), [rotation](../reports/yolov8_uav/Y8-UAV-A01-ROT3-R160/), [noise](../reports/yolov8_uav/Y8-UAV-A07-GAUSSIAN-R160/) |
| Five-seed resolution and exact H/V-flip confirmation | Completed seeds 17, 29, 43, 59 and 71. Retain R160 over B00. The paired H/V-flip interval included zero and the frozen confirmation rejected flips in this protocol. | [Study](preprocessing/yolov8_uav_r160_flips_five_seed_confirmation.md), [R160](../reports/yolov8_uav/Y8-UAV-R160/), [flips](../reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/) |
| Preprocessing closure, including DSM | Completed closure audit. Retained P01, original-polygon tight crop, R160 and RGB/255 for the development reference, with augmentation off. DSM remains outside the adopted pipeline. | [Pending-row audit](preprocessing/yolov8_uav_pending_preprocessing_audit.md), [freeze rationale](preprocessing/yolov8_uav_preprocessing_freeze_advisor_rationale.md) |

## Held-out development orthomosaics

Five-fold studies use 3,242 unique buildings in five orthomosaics. Each source
is held out once per condition. The registered detector endpoint is epoch 30
and confidence 0.50 for these comparisons. Kennedy-only experiments have 988
held-out buildings. Three of the five orthomosaics belong to Ian, so the folds
answer a source-transfer question. Laura is the reserved final event.

| Study | Evidence and outcome | Record |
|---|---|---|
| Strict source folds and ordinary control | Completed split audit and frozen reference. Each source is held out as a unit. Available group and duplicate checks passed. | [Protocol and ordinary reference](preprocessing/yolov8_uav_orthomosaic_looo.md), [split audit](../reports/yolov8_uav/Y8-UAV-ORTHO-LOOO-v1/) |
| Class-only tempered resampling | Completed five paired seed-17 folds. A small F1 gain came with 75 additional severe misses. Paired review distinguished underclassification from missed matches. | [Comparison](preprocessing/yolov8_uav_orthomosaic_looo.md#seed-17-result), [error review](preprocessing/yolov8_uav_resampling_error_review.md), [metrics](../reports/yolov8_uav/Y8-UAV-ORTHO-RESAMPLE-S17/) |
| Repeat-factor sampling | Completed five seed-17 candidate fits with reused controls. Increased pooled macro F1, lowered severe recall and added 36 severe misses. Formal decision pending metric wording. | [Preparation](preprocessing/yolov8_uav_repeat_factor_seed17_preparation.md), [review](preprocessing/yolov8_uav_repeat_factor_seed17_execution.md), [metrics](../reports/yolov8_uav/Y8-UAV-ORTHO-RFS-S17/) |
| Training bootstrap | Completed the first five-run seed-17 pilot. It failed all four pilot safeguards. The planned ensemble comparison remains pending. | [Preparation](preprocessing/yolov8_uav_stratified_bootstrap_preparation.md), [pilot](preprocessing/yolov8_uav_bootstrap_pilot_seed17_execution.md), [metrics](../reports/comparisons/bootstrap-pilot.json) |
| Strict-source H/V flips | Completed seed-17 and paired seed-29 blocks. Preserve the per-seed classification and severe-case tradeoffs. This uses a separate protocol from the within-source flips decision. | [Seed 17](preprocessing/yolov8_uav_orthomosaic_flips_seed17.md), [error review](preprocessing/yolov8_uav_orthomosaic_flips_error_review.md), [seed 29](preprocessing/yolov8_uav_paired_seed29.md), [seed-17 metrics](../reports/comparisons/strict-source-flips.json), [paired metrics](../reports/comparisons/strict-source-paired-seeds.json) |
| Severe alerts · ordinary/flip OR and matched workload | Completed cached comparisons. The mixed rule recovered more severe buildings than the ordinary model, with extra reviews at fixed confidence. At matched workload it did not consistently outperform flips alone. Decision pending. | [Fixed-confidence study](preprocessing/yolov8_uav_flips_or_alerts_seed17.md), [workload study](preprocessing/yolov8_uav_matched_workload_seed17_29.md), [alerts](../reports/comparisons/strict-source-alert-union.json), [workload metrics](../reports/comparisons/strict-source-matched-workload.json) |
| Strict-source shadows | Completed seed 17. Fewer severe misses, weaker exact-major recall in supported cells. Seeds 29/43 were prepared. | [Pilot](preprocessing/yolov8_uav_orthomosaic_shadow_seed17.md), [replication plan](preprocessing/yolov8_uav_orthomosaic_shadow_confirmation.md), [metrics](../reports/comparisons/strict-source-shadows.json) |
| Strict-source flips with mild brightness | Completed seed-17 comparison against ordinary R160 and flips. The same-seed results were reviewed and the incremental treatment was not promoted. | [Study](preprocessing/yolov8_uav_orthomosaic_flips_brightness_seed17.md), [metrics](../reports/comparisons/strict-source-flips-brightness.json) |
| MobileNetV3 Small, plain and H/V flips | Completed ten fits at seed 17. Nearly identical pooled macro F1; flips lowered severe recall and added 37 severe misses. Scientific decision pending. | [Study](preprocessing/uav_mobilenet_v3_small_seed17.md), [metrics](../reports/comparisons/mobilenet-classifier-flips.json) |
| YOLO26 and YOLO11 on Kennedy | Completed two comparisons against the historical same-fold YOLOv8 reference. Both increased severe misses. This is one source and seed. | [YOLO26](preprocessing/uav_yolo26_single_kennedy_seed17.md), [YOLO11](preprocessing/uav_yolo11_single_kennedy_seed17.md), [YOLO26 metrics](../reports/comparisons/yolo26-kennedy.json), [YOLO11 metrics](../reports/comparisons/yolo11-kennedy.json) |
| YOLO geometry with MobileNet or DINOv3 on Kennedy | Completed the initial frozen-encoder trial, later full-classifier training comparison and fixed Kennedy repeat. Track the reported reductions in scope and comparison populations. | [Initial trial](preprocessing/uav_hybrid_single_kennedy_seed17.md), [full training](preprocessing/uav_hybrid_finetune_seed17.md), [repeat results](preprocessing/uav_hybrid_fixed_kennedy_seed17_results.md), [initial metrics](../reports/comparisons/frozen-hybrids-kennedy.json), [full-training metrics](../reports/comparisons/finetuned-hybrids-kennedy.json), [repeat metrics](../reports/comparisons/fixed-kennedy-hybrid-repeat.json) |
| Five-orthomosaic YOLO, MobileNet and DINOv3 comparison | Completed. Pooled macro F1 was 0.42358 / 0.51657 / 0.44302. Severe recall was 64.07% / 59.58% / 42.27%. The reference remains YOLO. | [Results and limitations](preprocessing/uav_hybrid_five_orthomosaics_seed17_results.md), [metrics](../reports/comparisons/five-source-hybrids.json) |
| YOLO/MobileNet severe union | Completed cached test. The rule recovered 75 severe cases relative to YOLO at the cost of 121 more false alerts. Scientific decision pending. | [Results](preprocessing/uav_hybrid_severe_union_seed17_results.md), [metrics](../reports/comparisons/severe-union.json) |
| YOLO/MobileNet selective margin 0.20 | Completed cached test. The fixed rule failed the joint macro-F1 and severe-recall objective. Rejected for this rule and seed. | [Results](preprocessing/uav_hybrid_selective_margin_seed17_results.md), [metrics](../reports/comparisons/selective-margin.json) |
| RTMDet five-source comparison | An initial CPU timing gate failed. The registered run was completed in two sessions and independently reviewed. Pooled macro F1 improved from 0.42358 to 0.46291; severe recall fell from 64.07% to 56.01%. Two of five criteria passed. Scientific decision pending. | [Timing](preprocessing/uav_rtmdet_timing_seed17.md), [final results](preprocessing/uav_rtmdet_split_seed17_results.md), [metrics](../reports/comparisons/rtmdet-five-sources.json) |

## Prepared studies and open decisions

| Study | Current evidence | Record |
|---|---|---|
| Severe-positive classification loss | Proposed and audited against existing control errors. The registered comparison has no training result. | [Preparation](preprocessing/yolov8_uav_severe_positive_seed17_preparation.md) |
| Lightweight model selection and pretrained linear encoders | The lightweight proposal led to the completed MobileNet block above. The separate three-encoder linear probe has a preparation record. | [Proposal](preprocessing/uav_lightweight_model_selection_proposal.md), [linear screen](preprocessing/uav_pretrained_model_screen_seed17.md) |
| Pretrained segmentation and native instance models | Prepared broader screens. YOLO26 compatibility and timing were checked. The executed YOLO26, YOLO11 and RTMDet studies have their own results above. | [Pretrained segmentation](preprocessing/uav_pretrained_segmentation_seed17.md), [native instance screen](preprocessing/uav_native_instance_screen_seed17.md) |
| Nested source holdout for hybrids | The 3+1+1 design was prepared and superseded by the executed 4+1 comparison. | [Historical protocol](preprocessing/uav_hybrid_nested_orthomosaics_seed17.md) |
| Annotation-quality review and final unseen-event evaluation | Open. Any annotation-based training comparison needs a defined review rule, matched control and frozen evaluation scope. Laura stays reserved until the final protocol and model are fixed. | [Development and final-event protocol](preprocessing/uav_cross_event_validation_protocol.md) |

## Recording later work

Add the study ID, date, hypothesis, reference, evaluation boundary and seeds
before execution. After review, link the aggregate results and record the
minority-class effects, limitations and decision. Include outcomes that failed
the registered criteria or ended at a technical check. Label reused evidence
and keep the reserved final event isolated.
