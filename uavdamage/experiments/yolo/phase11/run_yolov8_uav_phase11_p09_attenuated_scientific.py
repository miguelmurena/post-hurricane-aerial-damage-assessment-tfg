#!/usr/bin/env python3
"""Run the one authorized 30-epoch P09 attenuated-v2 seed-17 experiment."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from uavdamage._logging import get_logger
from uavdamage._paths import ROOT
from uavdamage.experiments.yolo import run_yolov8_uav_phase9_baseline as yolo_baseline
from uavdamage.experiments.yolo.phase11.yolov8_uav_phase11_frozen_transforms import attenuated_exterior
from uavdamage.experiments.yolo.phase11.yolov8_uav_phase11_p04_mask import building_mask_from_yolo_label
from uavdamage.experiments.yolo.phase11.yolov8_uav_phase11_p09_attenuated import (
    PROTOCOL_VERSION,
    VARIANT_ID,
    validate_profile,
)

logger = get_logger(__name__)

shared = yolo_baseline  # Historical module alias.


DEFAULT_CONFIG = ROOT / "configs/yolov8_uav_phase11_p09_attenuated.json"
BASELINE_CONFIG = ROOT / "configs/yolov8_uav_phase9_baseline.json"
STATE_PATH = ROOT / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json"
BASELINE_VARIABILITY = ROOT / "reports/yolov8_uav/Y8-UAV-REGISTRY-REPEAT-v1/baseline_variability.json"
B00_SUMMARY = ROOT / "reports/yolov8_uav/Y8-UAV-B00/summary.json"
TIMING_REPORT = ROOT / "reports/yolov8_uav/Y8-UAV-P09-ATTENUATED/timing_epoch.json"
TIMING_REPORT_SHA256 = "99c54e362a3fdb27371bd3ab53066d9fa6dd1d15ffe5d96b880b3fe60c5c27f5"
RUN_ID = "Y8-UAV-P09-ATTENUATED__attenuated__seed17"
OUTPUT_ROOT = ROOT / f"outputs/yolov8_uav/{VARIANT_ID}/{RUN_ID}"
REPORT_ROOT = ROOT / f"reports/yolov8_uav/{VARIANT_ID}"
EVALUATION_IMAGE_ROOT = OUTPUT_ROOT / "evaluation_images"
FAILURE_REPORT = REPORT_ROOT / "scientific_attempt_01_failure.json"
BASELINE_TARGET_ROOT = Path(
    "outputs/yolov8_uav/Y8-UAV-B00/"
    "Y8-UAV-B00__baseline_no_augmentation__seed17/evaluation_targets"
)
BASELINE_TARGET_SHA256 = "9e4d41d000ebb19feefbc6b265e19c4bcf1746340b1381c01a576f578a898884"
SEED = 17
EPOCHS = 30


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_existing_output_state() -> None:
    require(not OUTPUT_ROOT.exists(), "P09 scientific output already exists; repetition is not authorized")
    require(not (REPORT_ROOT / "summary.json").exists(), "P09 scientific summary already exists")
    require(
        not (REPORT_ROOT / "comparison_to_b00_seed17.json").exists(),
        "P09 B00 scientific comparison already exists",
    )
    require(not FAILURE_REPORT.exists(), "A prior P09 scientific attempt already consumed authorization")


def validate_evidence(candidate: dict[str, Any]) -> None:
    required = {
        "no_training_audit.json": candidate["no_training_result"]["report_sha256"],
        "loader_integration_audit.json": candidate["no_training_result"]["loader_report_sha256"],
        "timing_epoch.json": TIMING_REPORT_SHA256,
    }
    for filename, expected in required.items():
        path = REPORT_ROOT / filename
        require(path.is_file(), f"Required P09 evidence is missing: {filename}")
        require(sha256_file(path) == expected, f"Required P09 evidence changed: {filename}")
    timing = json.loads(TIMING_REPORT.read_text(encoding="utf-8"))
    require(timing["status"] == "PASS", "P09 timing did not pass")
    require(timing["complete_timing_epochs"] == 1, "P09 timing epoch count changed")
    require(timing["seed"] == SEED, "P09 timing seed changed")
    require(timing["train_samples"] == 2270, "P09 timing TRAIN count changed")
    require(timing["validation_samples"] == 972, "P09 timing VALIDATION count changed")
    require(timing["projected_30_epoch_minutes"] == 51.8615, "P09 timing projection changed")
    require(
        timing["projected_30_epoch_minutes"] <= candidate["cost"]["hard_stop_above_minutes"],
        "P09 exceeds the hard stop",
    )
    require(timing["metrics_extracted_to_timing_report"] is False, "Timing metrics were extracted")
    require(timing["metrics_interpreted"] is False, "Timing metrics were interpreted")
    require(all(timing["checks"].values()), "A P09 timing safety check failed")


def load_candidate(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    candidate = json.loads(path.read_text(encoding="utf-8"))
    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    current = state["current_candidate"]
    require(candidate["candidate_id"] == VARIANT_ID, "Scientific runner is restricted to P09 attenuated")
    require(candidate["control"] == "Y8-UAV-B00", "P09 control changed")
    require(candidate["protocol_id"] == "Y8-UAV-PROTOCOL-v1", "Protocol changed")
    require(candidate["transform_protocol_version"] == PROTOCOL_VERSION, "P09 v2 changed")
    require(candidate["status"] == "SCIENTIFIC_RUN_SEED17_AUTHORIZED_NOT_STARTED", "P09 scientific status changed")
    require(candidate["timing_epoch_completed"] is True, "P09 timing did not complete")
    require(candidate["timing_authorization_consumed"] is True, "P09 timing state changed")
    require(candidate["scientific_training_authorized"] is True, "P09 scientific run is not authorized")
    require(candidate["scientific_training_completed"] is False, "P09 scientific run is already complete")
    require(candidate["scientific_authorization_consumed"] is False, "P09 scientific authorization was consumed")
    require(candidate["scientific_candidate_metrics_may_be_viewed"] is True, "Scientific metrics remain locked")
    require(candidate["candidate_metrics_may_be_viewed"] is False, "Timing metrics were unlocked")
    require(candidate["allowed_scientific_epochs"] == EPOCHS, "Scientific epoch count changed")
    require(candidate["allowed_scientific_seed"] == SEED, "Scientific seed changed")
    require(candidate["later_seed_authorized"] is False, "Another seed entered scope")
    require(candidate["repeat_authorized"] is False, "A repetition entered scope")
    require(candidate["next_candidate_preparation_authorized"] is False, "Another candidate entered scope")

    authorization = candidate["scientific_authorization"]
    require(authorization["approved_by"] == "Miguel", "Scientific approver changed")
    require(authorization["approval_date"] == "2026-08-17", "Scientific approval date changed")
    require(authorization["epochs"] == EPOCHS, "Authorized epochs changed")
    require(authorization["seed"] == SEED, "Authorized seed changed")
    require(authorization["train_samples"] == 2270, "Authorized TRAIN count changed")
    require(authorization["validation_samples"] == 972, "Authorized VALIDATION count changed")
    require(authorization["control"] == "Y8-UAV-B00", "Authorized control changed")
    require(authorization["approved_projection_minutes"] == 51.8615, "Approved projection changed")
    require(authorization["scientific_metrics_may_be_viewed"] is True, "Scientific metrics were not authorized")
    require(authorization["other_seed_authorized"] is False, "Another seed was authorized")
    require(authorization["repeat_authorized"] is False, "A repeat was authorized")
    require(authorization["other_candidate_authorized"] is False, "Another candidate was authorized")
    require(authorization["final_event_access_authorized"] is False, "Final event access was authorized")
    require(authorization["one_seed_keep_allowed"] is False, "One seed could produce KEEP")

    require(current["logical_id"] == VARIANT_ID, "P09 attenuated is not current")
    require(
        state["status"]
        == "P09_ATTENUATED_V2_SCIENTIFIC_SEED17_AUTHORIZED_NOT_STARTED_PARALLEL_M10_R160_PENDING_EXTERNAL_HANDOFF",
        "Shared P09 scientific status changed",
    )
    require(current["scientific_training_authorized"] is True, "Shared state does not authorize science")
    require(current["scientific_training_completed"] is False, "Shared state says science is complete")
    require(current["scientific_authorization_consumed"] is False, "Shared scientific authorization was consumed")
    require(current["scientific_candidate_metrics_may_be_viewed"] is True, "Shared metrics gate is locked")
    require(current["allowed_scientific_epochs"] == EPOCHS, "Shared epoch authorization changed")
    require(current["allowed_scientific_seed"] == SEED, "Shared seed authorization changed")
    require(current["later_seed_authorized"] is False, "Shared state authorized another seed")
    require(current["repeat_authorized"] is False, "Shared state authorized repetition")
    require(current["final_event_access_authorized"] is False, "Shared state authorized Laura")
    require(current["next_candidate_preparation_authorized"] is False, "Shared state authorized another candidate")
    require(state["next_candidate_locked_until_current_closure"] is True, "Next candidate is unlocked")
    require(state["next_candidate_locked_until_miguel_review"] is True, "Review gate is unlocked")
    validate_profile(candidate["profile"])
    validate_evidence(candidate)
    validate_existing_output_state()
    return candidate


def build_run_config(candidate: dict[str, Any]) -> dict[str, Any]:
    baseline = yolo_baseline.load_config(BASELINE_CONFIG)
    run = copy.deepcopy(baseline)
    run.pop("completion", None)
    run.update(
        {
            "experiment_id": VARIANT_ID,
            "run_id": RUN_ID,
            "phase": 11,
            "status": "SCIENTIFIC_RUN_SEED17_IN_PROGRESS",
            "dataset_summary": candidate["dataset"]["dataset_summary"],
            "materialized_manifest": candidate["dataset"]["materialized_manifest"],
            "dataset_yaml": candidate["dataset"]["dataset_yaml"],
            "expected_dataset_sha256": candidate["dataset"]["expected_dataset_sha256"],
            "expected_effective_assignment_sha256": candidate["dataset"]["expected_effective_assignment_sha256"],
            "expected_materialized_manifest_sha256": candidate["dataset"]["expected_materialized_manifest_sha256"],
            "output_root": str(OUTPUT_ROOT),
            "sanitized_report_root": str(REPORT_ROOT),
            "evaluation_image_root": str(EVALUATION_IMAGE_ROOT),
            "phase11_augmentation": copy.deepcopy(candidate["profile"]),
            "phase11_screen": {
                "candidate_id": VARIANT_ID,
                "family": "UAV-P09",
                "control": "Y8-UAV-B00",
                "changed_variable": "exact-label alpha-valid exterior RGB multiplier 1.00 to 0.50",
                "hypothesis": candidate["definition"]["hypothesis"],
                "seed": SEED,
                "decision_label": "PENDING_SCIENTIFIC_EVALUATION",
                "keep_allowed": False,
                "other_seed_authorized": False,
                "repeat_authorized": False,
                "next_candidate_preparation_authorized": False,
            },
        }
    )
    run["training"]["epochs"] = EPOCHS
    run["training"]["seed"] = SEED
    run["training"]["run_name"] = RUN_ID
    validate_run_config(candidate, baseline, run)
    run["evaluation"]["target_rasterization"].update(
        {
            "reference_root": str(BASELINE_TARGET_ROOT),
            "required_combined_mask_sha256": BASELINE_TARGET_SHA256,
        }
    )
    return run


def validate_run_config(candidate: dict[str, Any], baseline: dict[str, Any], run: dict[str, Any]) -> None:
    require(run["experiment_id"] == VARIANT_ID, "Unexpected scientific candidate")
    require(run["phase"] == 11, "Scientific phase changed")
    for key in ("weights", "environment", "evaluation", "final_event_seal", "protocol_id"):
        require(run[key] == baseline[key], f"B00 control changed: {key}")
    require(run["expected_counts"] == baseline["expected_counts"], "Population changed")
    training = run["training"]
    require(training["epochs"] == EPOCHS, "Scientific run must use 30 epochs")
    require(training["imgsz"] == 96, "B00 input size changed")
    require(training["batch"] == 16, "B00 batch changed")
    require(training["workers"] == 0, "Worker policy changed")
    require(training["seed"] == SEED, "Scientific seed changed")
    require(training["amp"] is False, "AMP changed")
    require(training["deterministic"] is True, "Determinism changed")
    require(training["patience"] == 0, "Early stopping entered science")
    require(training["save_period"] == 1, "Checkpoint schedule changed")
    require(
        all(float(value) == 0.0 for value in training["augmentation"].values()),
        "Random augmentation entered science",
    )
    require(run["phase11_augmentation"] == candidate["profile"], "P09 profile changed")
    require(
        yolo_baseline.augmentation_profile(run) == candidate["profile"],
        "Shared trainer did not register P09 v2",
    )
    require(run["phase11_screen"]["keep_allowed"] is False, "One seed could produce KEEP")
    require(run["phase11_screen"]["other_seed_authorized"] is False, "Another seed entered science")
    require(run["phase11_screen"]["repeat_authorized"] is False, "A repeat entered science")


def validate_inputs(candidate: dict[str, Any]) -> dict[str, Any]:
    run = build_run_config(candidate)
    rows, input_audit = yolo_baseline.validate_inputs(run)
    environment = yolo_baseline.environment_record(run)
    yolo_baseline.validate_environment(run, environment)
    require(len(rows) == 3242, "Full P09 population was not selected")
    require(input_audit["counts"] == {"TRAIN": 2270, "VALIDATION": 972}, "Split changed")
    require(input_audit["final_event_audit"]["sealed_references"] == 0, "Final event entered science")
    require(input_audit["source_data_reads_from_final_event"] == 0, "Final-event source was read")
    return {"run_config": run, "rows": rows, "input_audit": input_audit, "environment": environment}


def prepare_evaluation_images(candidate: dict[str, Any], rows: list[dict[str, str]]) -> dict[str, Any]:
    validation = sorted(
        (row for row in rows if row["future_split"] == "VALIDATION"),
        key=lambda row: row["sample_id"],
    )
    require(not EVALUATION_IMAGE_ROOT.exists(), "Refusing partial or repeated P09 evaluation images")
    EVALUATION_IMAGE_ROOT.mkdir(parents=True)
    phase7_root = ROOT / Path(candidate["dataset"]["materialized_manifest"]).parent
    aggregate = hashlib.sha256()
    changed = 0
    invalid_nonblack = 0
    building_max_abs_difference = 0
    for row in validation:
        sample_id = row["sample_id"]
        image_path = phase7_root / row["image_path"]
        validity_path = phase7_root / row["validity_path"]
        label_path = phase7_root / row["label_path"]
        require(sha256_file(label_path) == row["label_sha256"], "P09 evaluation label changed")
        with Image.open(image_path) as image:
            b00 = np.asarray(image.convert("RGB"), dtype=np.uint8)
        with Image.open(validity_path) as image:
            valid = np.asarray(image.convert("L"), dtype=np.uint8) > 0
        building = building_mask_from_yolo_label(
            label_path.read_text(encoding="utf-8"), size=b00.shape[0]
        )
        transformed = attenuated_exterior(b00, valid, building, 0.5)
        changed += int(not np.array_equal(transformed, b00))
        invalid_nonblack += int(np.count_nonzero(transformed[~valid]))
        if np.any(valid & building):
            delta = np.abs(
                transformed[valid & building].astype(np.int16)
                - b00[valid & building].astype(np.int16)
            )
            building_max_abs_difference = max(
                building_max_abs_difference, int(delta.max(initial=0))
            )
        output_path = EVALUATION_IMAGE_ROOT / f"{sample_id}.png"
        Image.fromarray(transformed, mode="RGB").save(output_path, format="PNG", compress_level=9)
        aggregate.update(sample_id.encode("ascii"))
        aggregate.update(bytes.fromhex(sha256_file(output_path)))
    require(len(validation) == 972, "P09 evaluation population changed")
    require(changed == 952, "P09 changed VALIDATION count no longer matches the static audit")
    require(invalid_nonblack == 0, "P09 evaluation invalid RGB is not black")
    require(building_max_abs_difference == 0, "P09 evaluation building RGB changed")
    summary = {
        "status": "PASS",
        "candidate_id": VARIANT_ID,
        "role": "VALIDATION",
        "samples": len(validation),
        "changed_samples": changed,
        "invalid_rgb_nonblack_values": invalid_nonblack,
        "building_rgb_maximum_absolute_difference": building_max_abs_difference,
        "aggregate_image_sha256": aggregate.hexdigest(),
        "transform_protocol_version": PROTOCOL_VERSION,
        "building_geometry_source": candidate["profile"]["building_geometry_source"],
        "exterior_multiplier": candidate["profile"]["exterior_multiplier"],
        "pixel_application_stage": candidate["profile"]["pixel_application_stage"],
        "labels_masks_and_validity_changed": False,
        "final_event_references": 0,
        "final_event_source_reads": 0,
    }
    yolo_baseline.write_json(EVALUATION_IMAGE_ROOT / "summary.json", summary)
    return summary


def candidate_metrics(summary: dict[str, Any]) -> dict[str, Any]:
    pooled = summary["metrics"]["pooled"]["damage_and_ignore_aware_segmentation"]
    sources = {
        name: values["damage_and_ignore_aware_segmentation"]["macro_f1"]
        for name, values in summary["metrics"]["by_source"].items()
    }
    return {
        "equal_source_macro_f1": sum(sources.values()) / len(sources),
        "source_macro_f1": sources,
        "pooled_macro_f1": pooled["macro_f1"],
        "pooled_weighted_f1": pooled["weighted_f1"],
        "balanced_accuracy": pooled["balanced_accuracy"],
        "building_coverage": pooled["building_coverage"],
        "missed_building_rate": pooled["missed_building_rate"],
        "combined_major_destroyed_recall": pooled["combined_major_destroyed_recall"],
        "major_recall": pooled["class_metrics"]["major damage"]["recall"],
        "destroyed_recall": pooled["class_metrics"]["destroyed"]["recall"],
        "dangerous_false_negative_count": pooled["dangerous_false_negative_count"],
        "ignore_aware_dice": pooled["ignore_aware_dice"],
        "ignore_aware_foreground_mean_iou": pooled["ignore_aware_foreground_mean_iou"],
        "ignore_aware_mask_map50_95": summary["metrics"]["pooled"]["ignore_aware_mask_detection"]["map50_95"],
        "class_metrics": pooled["class_metrics"],
        "confusion_matrix": pooled["confusion_matrix"],
        "confusion_matrix_columns": pooled["confusion_matrix_columns"],
    }


def baseline_seed17_metrics() -> dict[str, Any]:
    summary = json.loads(B00_SUMMARY.read_text(encoding="utf-8"))
    pooled = summary["pooled_metrics"]
    sources = {
        name: values["macro_f1"]
        for name, values in summary["metrics_by_source"].items()
    }
    return {
        "equal_source_macro_f1": sum(sources.values()) / len(sources),
        "source_macro_f1": sources,
        "pooled_macro_f1": pooled["macro_f1"],
        "pooled_weighted_f1": pooled["weighted_f1"],
        "balanced_accuracy": pooled["balanced_accuracy"],
        "building_coverage": pooled["building_coverage"],
        "missed_building_rate": pooled["missed_building_rate"],
        "combined_major_destroyed_recall": pooled["combined_major_destroyed_recall"],
        "major_recall": pooled["class_metrics"]["major damage"]["recall"],
        "destroyed_recall": pooled["class_metrics"]["destroyed"]["recall"],
        "dangerous_false_negative_count": pooled["dangerous_false_negative_count"],
        "ignore_aware_dice": pooled["ignore_aware_dice"],
        "ignore_aware_foreground_mean_iou": pooled["ignore_aware_foreground_mean_iou"],
        "ignore_aware_mask_map50_95": pooled["ignore_aware_mask_map50_95"],
        "class_metrics": pooled["class_metrics"],
        "confusion_matrix": pooled["confusion_matrix"],
        "confusion_matrix_columns": pooled["confusion_matrix_columns"],
    }


def compare_to_b00(summary: dict[str, Any], evaluation_images: dict[str, Any]) -> dict[str, Any]:
    variability = json.loads(BASELINE_VARIABILITY.read_text(encoding="utf-8"))
    baseline = baseline_seed17_metrics()
    candidate = candidate_metrics(summary)
    source_deltas = {
        source: candidate["source_macro_f1"][source] - baseline["source_macro_f1"][source]
        for source in sorted(baseline["source_macro_f1"])
    }
    scalar_keys = (
        "equal_source_macro_f1",
        "pooled_macro_f1",
        "pooled_weighted_f1",
        "balanced_accuracy",
        "building_coverage",
        "missed_building_rate",
        "combined_major_destroyed_recall",
        "major_recall",
        "destroyed_recall",
        "dangerous_false_negative_count",
        "ignore_aware_dice",
        "ignore_aware_foreground_mean_iou",
        "ignore_aware_mask_map50_95",
    )
    deltas = {key: candidate[key] - baseline[key] for key in scalar_keys}
    deltas["source_macro_f1"] = source_deltas
    deltas["class_recall"] = {
        name: candidate["class_metrics"][name]["recall"] - baseline["class_metrics"][name]["recall"]
        for name in sorted(baseline["class_metrics"])
    }
    deltas["class_f1"] = {
        name: candidate["class_metrics"][name]["f1"] - baseline["class_metrics"][name]["f1"]
        for name in sorted(baseline["class_metrics"])
    }
    boundaries = variability["decision_boundaries"]
    boundary = boundaries["strong_improvement_equal_source_macro_f1_delta_strictly_greater_than"]
    all_scientific_checks = all(summary["checks"].values()) and evaluation_images["status"] == "PASS"
    strong_checks = {
        "equal_source_delta_strictly_above_boundary": deltas["equal_source_macro_f1"] > boundary,
        "at_least_three_nonnegative_sources": sum(value >= 0.0 for value in source_deltas.values())
        >= boundaries["minimum_nonnegative_source_count_for_strong_improvement"],
        "major_recall_drop_within_0p05": deltas["major_recall"] >= -boundaries["maximum_major_recall_drop"],
        "destroyed_recall_drop_within_0p05": deltas["destroyed_recall"] >= -boundaries["maximum_destroyed_recall_drop"],
        "all_scientific_checks_pass": all_scientific_checks,
    }
    reject_checks = {
        "equal_source_delta_strictly_below_negative_boundary": deltas["equal_source_macro_f1"] < -boundary,
        "major_recall_does_not_improve_by_0p05": deltas["major_recall"] < 0.05,
        "destroyed_recall_does_not_improve_by_0p05": deltas["destroyed_recall"] < 0.05,
        "dangerous_false_negatives_do_not_decrease": deltas["dangerous_false_negative_count"] >= 0,
        "all_scientific_checks_pass": all_scientific_checks,
    }
    if all(strong_checks.values()):
        decision = "NEEDS FULL DATA — STRONG IMPROVEMENT"
    elif all(reject_checks.values()):
        decision = "REJECT"
    else:
        decision = "NEEDS FULL DATA — INCONCLUSIVE"
    selected = summary["selected_checkpoint"]
    comparison = {
        "status": "PASS",
        "candidate_id": VARIANT_ID,
        "transform_protocol_version": PROTOCOL_VERSION,
        "control": "Y8-UAV-B00",
        "seed": SEED,
        "decision": decision,
        "keep_allowed": False,
        "historical_registry_decision": "PENDING",
        "claim_boundary": "within-source development validation only",
        "selected_checkpoint": {
            "epoch": selected["epoch"],
            "confidence_threshold": selected["confidence_threshold"],
            "sha256": selected["sha256"],
            "ultralytics_best_pt_used_for_selection": selected["ultralytics_best_pt_used_for_selection"],
        },
        "candidate_metrics": candidate,
        "baseline_seed17_metrics": baseline,
        "candidate_minus_b00": deltas,
        "decision_boundary": boundary,
        "strong_improvement_checks": strong_checks,
        "large_deterioration_reject_checks": reject_checks,
        "evaluation_preprocessing": evaluation_images,
        "scientific_checks": summary["checks"],
        "other_seed_authorized": False,
        "repeat_authorized": False,
        "other_candidate_authorized": False,
        "final_event": {
            "name": "Hurricane Laura",
            "references": 0,
            "source_reads": 0,
            "status": "SEALED",
        },
        "next_gate": "CLOSE_P09_ATTENUATED_SEED17_WITH_MIGUEL_BEFORE_ANY_LATER_SEED_OR_CANDIDATE",
    }
    yolo_baseline.write_json(OUTPUT_ROOT / "comparison_to_b00_seed17.json", comparison)
    yolo_baseline.write_json(REPORT_ROOT / "comparison_to_b00_seed17.json", comparison)
    return comparison


def write_state(status: str, consumed: bool, completed: bool, result: dict[str, Any] | None = None) -> None:
    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    current = state["current_candidate"]
    require(current["logical_id"] == VARIANT_ID, "Shared candidate changed during P09 run")
    state["status"] = status
    current["scientific_authorization_consumed"] = consumed
    current["scientific_training_completed"] = completed
    if result is not None:
        current["scientific_result"] = result
        current["next_gate"] = result["next_gate"]
    yolo_baseline.write_json(STATE_PATH, state)


def consume_authorization(config_path: Path, candidate: dict[str, Any]) -> None:
    candidate["scientific_authorization_consumed"] = True
    candidate["status"] = "SCIENTIFIC_SEED17_IN_PROGRESS_AUTHORIZATION_CONSUMED"
    yolo_baseline.write_json(config_path, candidate)
    write_state(
        "P09_ATTENUATED_V2_SCIENTIFIC_SEED17_IN_PROGRESS_AUTHORIZATION_CONSUMED_PARALLEL_M10_R160_PENDING_EXTERNAL_HANDOFF",
        consumed=True,
        completed=False,
    )


def complete_authorization(config_path: Path, candidate: dict[str, Any], result: dict[str, Any]) -> None:
    candidate["scientific_authorization_consumed"] = True
    candidate["scientific_training_completed"] = True
    candidate["scientific_result"] = result
    candidate["status"] = "SCIENTIFIC_SEED17_COMPLETE_WAITING_MIGUEL_REVIEW"
    candidate["next_gate"] = result["next_gate"]
    yolo_baseline.write_json(config_path, candidate)
    write_state(
        "P09_ATTENUATED_V2_SCIENTIFIC_SEED17_COMPLETE_WAITING_MIGUEL_REVIEW_PARALLEL_M10_R160_PENDING_EXTERNAL_HANDOFF",
        consumed=True,
        completed=True,
        result=result,
    )


def mark_failed(config_path: Path, error: Exception) -> None:
    candidate = json.loads(config_path.read_text(encoding="utf-8"))
    if candidate.get("scientific_authorization_consumed") is not True:
        return
    if candidate.get("scientific_training_completed") is True:
        return
    failure = {
        "status": "FAILED_AUTHORIZATION_CONSUMED",
        "candidate_id": VARIANT_ID,
        "error_type": type(error).__name__,
        "error_message": str(error),
        "rerun_authorized": False,
        "scientific_metrics_may_be_viewed": True,
        "next_gate": "RETURN_FAILURE_TO_MIGUEL_DO_NOT_RERUN",
    }
    yolo_baseline.write_json(FAILURE_REPORT, failure)
    candidate["status"] = "SCIENTIFIC_ATTEMPT_FAILED_AUTHORIZATION_CONSUMED"
    candidate["scientific_failure"] = failure
    yolo_baseline.write_json(config_path, candidate)
    write_state(
        "P09_ATTENUATED_V2_SCIENTIFIC_ATTEMPT_FAILED_AUTHORIZATION_CONSUMED_PARALLEL_M10_R160_PENDING_EXTERNAL_HANDOFF",
        consumed=True,
        completed=False,
        result=failure,
    )


def load_reporting_recovery(config_path: Path) -> tuple[
    dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]
]:
    """Validate a reporting-only recovery after completed training/evaluation."""

    candidate = json.loads(config_path.read_text(encoding="utf-8"))
    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    current = state["current_candidate"]
    require(candidate["candidate_id"] == VARIANT_ID, "Recovery is restricted to P09 attenuated")
    require(
        candidate["status"] == "SCIENTIFIC_ATTEMPT_FAILED_AUTHORIZATION_CONSUMED",
        "P09 is not in the registered reporting-failure state",
    )
    require(candidate["scientific_authorization_consumed"] is True, "Scientific authorization is not consumed")
    require(candidate["scientific_training_completed"] is False, "P09 was already marked complete")
    require(candidate["repeat_authorized"] is False, "A repeat was authorized")
    require(candidate["later_seed_authorized"] is False, "Another seed was authorized")
    require(
        candidate["scientific_authorization"]["final_event_access_authorized"] is False,
        "Final event access was authorized",
    )
    require(FAILURE_REPORT.is_file(), "The registered P09 failure report is missing")
    failure = json.loads(FAILURE_REPORT.read_text(encoding="utf-8"))
    require(failure["status"] == "FAILED_AUTHORIZATION_CONSUMED", "Failure status changed")
    require(failure["error_type"] == "TypeError", "Unexpected P09 failure type")
    require(failure["error_message"] == "'NoneType' object is not subscriptable", "Unexpected P09 failure message")

    require(current["logical_id"] == VARIANT_ID, "P09 attenuated is not current")
    require(
        state["status"]
        == (
            "P09_ATTENUATED_V2_SCIENTIFIC_ATTEMPT_FAILED_AUTHORIZATION_CONSUMED_PARALLEL_M10_R160_PENDING_"
            "EXTERNAL_HANDOFF"
        ),
        "Shared P09 failure status changed",
    )
    require(current["scientific_authorization_consumed"] is True, "Shared authorization is not consumed")
    require(current["scientific_training_completed"] is False, "Shared state already says complete")
    require(current["repeat_authorized"] is False, "Shared state authorized repetition")
    require(current["later_seed_authorized"] is False, "Shared state authorized another seed")
    require(current["final_event_access_authorized"] is False, "Shared state authorized Laura")

    completion_path = OUTPUT_ROOT / "training_complete.json"
    full_summary_path = OUTPUT_ROOT / "summary.json"
    evaluation_summary_path = EVALUATION_IMAGE_ROOT / "summary.json"
    require(completion_path.is_file(), "Completed P09 training record is missing")
    require(full_summary_path.is_file(), "Completed P09 evaluation summary is missing")
    require(evaluation_summary_path.is_file(), "P09 evaluation-image summary is missing")
    require((REPORT_ROOT / "summary.json").is_file(), "Sanitized P09 summary is missing")
    require(
        not (REPORT_ROOT / "comparison_to_b00_seed17.json").exists()
        and not (OUTPUT_ROOT / "comparison_to_b00_seed17.json").exists(),
        "P09 comparison already exists; recovery refuses repetition",
    )

    training = json.loads(completion_path.read_text(encoding="utf-8"))
    summary = json.loads(full_summary_path.read_text(encoding="utf-8"))
    evaluation_images = json.loads(evaluation_summary_path.read_text(encoding="utf-8"))
    require(training["status"] == "PASS", "P09 training did not pass")
    require(training["epochs_completed"] == EPOCHS, "P09 did not complete 30 epochs")
    require(training["epoch_checkpoint_count"] == EPOCHS, "P09 does not have 30 checkpoints")
    require(training["run_id"] == RUN_ID, "P09 completed run ID changed")
    require(training["registered_augmentation_profile"] == candidate["profile"], "P09 completed profile changed")
    require(summary["status"] == "COMPLETE", "P09 evaluation did not complete")
    require(summary["experiment_id"] == VARIANT_ID, "P09 evaluation candidate changed")
    require(summary["run_id"] == RUN_ID, "P09 evaluation run changed")
    require(summary["checks"]["all_30_epochs_completed"] is True, "P09 evaluation lacks 30 epochs")
    require(summary["checks"]["all_30_epoch_checkpoints_present"] is True, "P09 checkpoints are incomplete")
    require(summary["checks"]["all_30_epochs_evaluated"] is True, "P09 did not evaluate all epochs")
    require(summary["checks"]["all_570_epoch_threshold_pairs_evaluated"] is True, "P09 grid is incomplete")
    require(all(summary["checks"].values()), "A completed P09 scientific check failed")
    require(evaluation_images["status"] == "PASS", "P09 evaluation images did not pass")
    require(evaluation_images["samples"] == 972, "P09 evaluation population changed")
    require(evaluation_images["changed_samples"] == 952, "P09 evaluation transform count changed")
    require(evaluation_images["final_event_references"] == 0, "Final event entered P09 evaluation")
    require(evaluation_images["final_event_source_reads"] == 0, "Final event was read")
    return candidate, training, summary, evaluation_images


def recover_completed_reporting(config_path: Path) -> dict[str, Any]:
    candidate, training, summary, evaluation_images = load_reporting_recovery(config_path)
    comparison = compare_to_b00(summary, evaluation_images)
    deltas = comparison["candidate_minus_b00"]
    result = {
        "status": "PASS",
        "candidate_id": VARIANT_ID,
        "transform_protocol_version": PROTOCOL_VERSION,
        "seed": SEED,
        "scientific_epochs_completed": training["epochs_completed"],
        "decision": comparison["decision"],
        "keep_allowed": False,
        "selected_epoch": comparison["selected_checkpoint"]["epoch"],
        "selected_confidence_threshold": comparison["selected_checkpoint"]["confidence_threshold"],
        "equal_source_macro_f1": comparison["candidate_metrics"]["equal_source_macro_f1"],
        "equal_source_macro_f1_delta": deltas["equal_source_macro_f1"],
        "pooled_macro_f1": comparison["candidate_metrics"]["pooled_macro_f1"],
        "pooled_macro_f1_delta": deltas["pooled_macro_f1"],
        "major_recall_delta": deltas["major_recall"],
        "destroyed_recall_delta": deltas["destroyed_recall"],
        "dangerous_false_negative_delta": deltas["dangerous_false_negative_count"],
        "nonnegative_source_count": sum(value >= 0.0 for value in deltas["source_macro_f1"].values()),
        "all_scientific_checks_pass": all(comparison["scientific_checks"].values()),
        "scientific_authorization_consumed": True,
        "reporting_recovered_without_retraining": True,
        "model_loaded_during_recovery": False,
        "epochs_run_during_recovery": 0,
        "checkpoint_inference_repeated_during_recovery": False,
        "other_seed_authorized": False,
        "repeat_authorized": False,
        "other_candidate_authorized": False,
        "laura_references": 0,
        "laura_source_reads": 0,
        "failure_report_preserved": FAILURE_REPORT.relative_to(ROOT).as_posix(),
        "summary_report": (REPORT_ROOT / "summary.json").relative_to(ROOT).as_posix(),
        "summary_report_sha256": sha256_file(REPORT_ROOT / "summary.json"),
        "comparison_report": (REPORT_ROOT / "comparison_to_b00_seed17.json").relative_to(ROOT).as_posix(),
        "comparison_report_sha256": sha256_file(REPORT_ROOT / "comparison_to_b00_seed17.json"),
        "next_gate": "CLOSE_P09_ATTENUATED_SEED17_WITH_MIGUEL_BEFORE_ANY_LATER_SEED_OR_CANDIDATE",
    }
    candidate["scientific_reporting_recovery"] = {
        "status": "PASS",
        "reason": (
            "candidate_metrics computed values but returned None because its return block was misplaced "
            "during implementation"
        ),
        "training_repeated": False,
        "checkpoint_inference_repeated": False,
        "model_loaded": False,
        "epochs_run": 0,
        "failure_report_preserved": FAILURE_REPORT.relative_to(ROOT).as_posix(),
    }
    complete_authorization(config_path, candidate, result)
    return result


def run_scientific(config_path: Path, candidate: dict[str, Any]) -> dict[str, Any]:
    validated = validate_inputs(candidate)
    run = validated["run_config"]
    rows = validated["rows"]
    input_audit = copy.deepcopy(validated["input_audit"])
    environment = validated["environment"]
    consume_authorization(config_path, candidate)

    OUTPUT_ROOT.mkdir(parents=True)
    evaluation_images = prepare_evaluation_images(candidate, rows)
    input_audit["p09_evaluation_preprocessing"] = evaluation_images
    yolo_baseline.write_json(OUTPUT_ROOT / "authorization_snapshot.json", candidate["scientific_authorization"])
    yolo_baseline.write_json(OUTPUT_ROOT / "input_audit.json", input_audit)
    yolo_baseline.write_json(OUTPUT_ROOT / "resolved_scientific_config.json", run)
    yolo_baseline.write_json(OUTPUT_ROOT / "environment.json", environment)
    training = yolo_baseline.run_training(run, OUTPUT_ROOT, input_audit)
    summary = yolo_baseline.run_evaluation(run, OUTPUT_ROOT, rows, input_audit, training)
    summary["phase11_screen"] = copy.deepcopy(run["phase11_screen"])
    yolo_baseline.write_json(OUTPUT_ROOT / "summary.json", summary)
    yolo_baseline.write_json(REPORT_ROOT / "summary.json", yolo_baseline.sanitized_summary(summary))
    comparison = compare_to_b00(summary, evaluation_images)
    deltas = comparison["candidate_minus_b00"]
    result = {
        "status": "PASS",
        "candidate_id": VARIANT_ID,
        "transform_protocol_version": PROTOCOL_VERSION,
        "seed": SEED,
        "scientific_epochs_completed": training["epochs_completed"],
        "decision": comparison["decision"],
        "keep_allowed": False,
        "selected_epoch": comparison["selected_checkpoint"]["epoch"],
        "selected_confidence_threshold": comparison["selected_checkpoint"]["confidence_threshold"],
        "equal_source_macro_f1": comparison["candidate_metrics"]["equal_source_macro_f1"],
        "equal_source_macro_f1_delta": deltas["equal_source_macro_f1"],
        "pooled_macro_f1": comparison["candidate_metrics"]["pooled_macro_f1"],
        "pooled_macro_f1_delta": deltas["pooled_macro_f1"],
        "major_recall_delta": deltas["major_recall"],
        "destroyed_recall_delta": deltas["destroyed_recall"],
        "dangerous_false_negative_delta": deltas["dangerous_false_negative_count"],
        "nonnegative_source_count": sum(value >= 0.0 for value in deltas["source_macro_f1"].values()),
        "all_scientific_checks_pass": all(comparison["scientific_checks"].values()),
        "scientific_authorization_consumed": True,
        "other_seed_authorized": False,
        "repeat_authorized": False,
        "other_candidate_authorized": False,
        "laura_references": 0,
        "laura_source_reads": 0,
        "summary_report": (REPORT_ROOT / "summary.json").relative_to(ROOT).as_posix(),
        "summary_report_sha256": sha256_file(REPORT_ROOT / "summary.json"),
        "comparison_report": (REPORT_ROOT / "comparison_to_b00_seed17.json").relative_to(ROOT).as_posix(),
        "comparison_report_sha256": sha256_file(REPORT_ROOT / "comparison_to_b00_seed17.json"),
        "next_gate": "CLOSE_P09_ATTENUATED_SEED17_WITH_MIGUEL_BEFORE_ANY_LATER_SEED_OR_CANDIDATE",
    }
    complete_authorization(config_path, candidate, result)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--stage", choices=("validate", "all", "recover"), default="validate")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.stage == "recover":
        result = recover_completed_reporting(args.config)
        logger.info("P09_ATTENUATED_SCIENTIFIC_RECOVERY_HANDOFF_BEGIN")
        logger.info(json.dumps(result, indent=2, sort_keys=True))
        logger.info("P09_ATTENUATED_SCIENTIFIC_RECOVERY_HANDOFF_END")
        return
    candidate = load_candidate(args.config)
    if args.stage == "validate":
        validated = validate_inputs(candidate)
        result = {
            "status": "PASS",
            "candidate_id": VARIANT_ID,
            "transform_protocol_version": PROTOCOL_VERSION,
            "samples": validated["input_audit"]["total"],
            "train": validated["input_audit"]["counts"]["TRAIN"],
            "validation": validated["input_audit"]["counts"]["VALIDATION"],
            "epochs_started": 0,
            "model_loaded": False,
            "scientific_epochs_authorized": EPOCHS,
            "seed_authorized": SEED,
            "scientific_metrics_authorized": True,
            "other_seed_authorized": False,
            "repeat_authorized": False,
            "other_candidate_authorized": False,
            "next_candidate_preparation_authorized": False,
            "laura_references": 0,
            "laura_source_reads": 0,
            "next_gate": "RUN_EXACTLY_ONCE_WITH_STAGE_ALL",
        }
        logger.info("P09_ATTENUATED_SCIENTIFIC_PREFLIGHT_BEGIN")
        logger.info(json.dumps(result, indent=2, sort_keys=True))
        logger.info("P09_ATTENUATED_SCIENTIFIC_PREFLIGHT_END")
        return
    try:
        result = run_scientific(args.config, candidate)
    except Exception as exc:
        mark_failed(args.config, exc)
        raise
    logger.info("P09_ATTENUATED_SCIENTIFIC_HANDOFF_BEGIN")
    logger.info(json.dumps(result, indent=2, sort_keys=True))
    logger.info("P09_ATTENUATED_SCIENTIFIC_HANDOFF_END")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        failure = {
            "status": "FAIL",
            "candidate_id": VARIANT_ID,
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "rerun_authorized": False,
            "instruction": "DO_NOT_RERUN_RETURN_THIS_BLOCK",
        }
        logger.error("P09_ATTENUATED_SCIENTIFIC_FAILURE_HANDOFF_BEGIN")
        logger.error(json.dumps(failure, indent=2, sort_keys=True))
        logger.error("P09_ATTENUATED_SCIENTIFIC_FAILURE_HANDOFF_END")
        raise
