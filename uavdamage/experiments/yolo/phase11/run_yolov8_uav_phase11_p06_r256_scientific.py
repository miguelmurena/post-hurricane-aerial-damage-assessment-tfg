#!/usr/bin/env python3
"""Run the one authorized 30-epoch Y8-UAV-P06-R256 seed-17 experiment.

The primary registered control is B00 at 96px. R160 is reported as a secondary
incremental-resolution control. Seed 17 is the only authorized scientific
seed; seeds 29/43, repetitions, other candidates and final-event access are
fail-closed.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from uavdamage._logging import get_logger
from uavdamage._paths import ROOT
from uavdamage.experiments.yolo import run_yolov8_uav_phase9_baseline as yolo_baseline

logger = get_logger(__name__)

shared = yolo_baseline  # Historical module alias.


DEFAULT_CONFIG = ROOT / "configs/yolov8_uav_phase11_p06_r256.json"
STATE_PATH = ROOT / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json"
BASELINE_CONFIG = ROOT / "configs/yolov8_uav_phase9_baseline.json"
BASELINE_VARIABILITY = ROOT / "reports/yolov8_uav/Y8-UAV-REGISTRY-REPEAT-v1/baseline_variability.json"
B00_SUMMARY = ROOT / "reports/yolov8_uav/Y8-UAV-B00/summary.json"
R160_SUMMARY = ROOT / "reports/yolov8_uav/Y8-UAV-R160/summary.json"
TIMING_REPORT = ROOT / "reports/yolov8_uav/Y8-UAV-P06-R256/timing_epoch.json"
TIMING_REPORT_SHA256 = "48efb7c63308a064bdc440ab25f8a056d482993f86d8cbaaf9bc3f7e9dacd306"
CANDIDATE_ID = "Y8-UAV-P06-R256"
DATASET_VARIANT_ID = "Y8-UAV-R256"
SEED = 17
EPOCHS = 30
RUN_ID = "Y8-UAV-P06-R256__resolution_256__seed17"
OUTPUT_ROOT = ROOT / f"outputs/yolov8_uav/{CANDIDATE_ID}/{RUN_ID}"
REPORT_ROOT = ROOT / f"reports/yolov8_uav/{CANDIDATE_ID}/seed17"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_existing_output_state() -> None:
    require(not OUTPUT_ROOT.exists(), "R256 scientific output already exists; repetition is not authorized")
    require(not (REPORT_ROOT / "summary.json").exists(), "R256 scientific summary already exists")
    require(
        not (REPORT_ROOT / "comparison_to_b00_seed17.json").exists(),
        "R256 B00 comparison already exists",
    )
    require(
        not (REPORT_ROOT / "comparison_to_r160_seed17.json").exists(),
        "R256 R160 comparison already exists",
    )


def load_candidate(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    require(config["candidate_id"] == CANDIDATE_ID, "Scientific runner is restricted to R256")
    require(config["dataset_variant_id"] == DATASET_VARIANT_ID, "R256 dataset ID changed")
    require(config["control"] == "Y8-UAV-B00", "Registered R256 control changed")
    require(config["protocol_id"] == "Y8-UAV-PROTOCOL-v1", "Protocol changed")
    require(config["status"] == "SCIENTIFIC_SEED17_AUTHORIZED_NOT_STARTED", "R256 scientific status changed")
    require(config["variant"]["input_size"] == 256, "R256 input size changed")
    require(config["variant"]["context_margin_fraction"] == 0.0, "A context margin entered R256")
    require(config["variant"]["geometry"] == "original_polygon_0pct", "R256 geometry changed")
    require(config["timing_epoch_completed"] is True, "R256 timing has not completed")
    require(config["timing_authorization_consumed"] is True, "Timing authorization is not consumed")
    require(config["scientific_training_authorized"] is True, "R256 scientific run is not authorized")
    require(config["scientific_authorization_consumed"] is False, "R256 scientific authorization was consumed")
    require(config["scientific_training_completed"] is False, "R256 scientific run is already complete")
    require(config["scientific_candidate_metrics_may_be_viewed"] is True, "Scientific metrics remain locked")
    require(config["candidate_metrics_may_be_viewed"] is False, "Timing metrics were unlocked")
    require(config["allowed_scientific_epochs"] == EPOCHS, "Scientific epoch count changed")
    require(config["allowed_scientific_seed"] == SEED, "Scientific seed changed")
    require(config["unauthorized_scientific_seeds"] == [29, 43], "Later-seed gate changed")
    require(config["next_candidate_preparation_authorized"] is False, "Another candidate entered scope")
    require(config["final_event_must_remain_sealed"] is True, "Final-event seal changed")

    authorization = config["scientific_authorization"]
    require(authorization["approved_by"] == "Miguel", "Scientific approver changed")
    require(authorization["approval_date"] == "2026-08-16", "Scientific approval date changed")
    require(authorization["epochs"] == EPOCHS, "Authorized epochs changed")
    require(authorization["seed"] == SEED, "Authorized seed changed")
    require(authorization["approved_projection_minutes"] == 192.7345, "Approved time changed")
    require(authorization["seeds_29_and_43_authorized"] is False, "Seeds 29/43 entered scope")
    require(authorization["repeat_authorized"] is False, "A repetition entered scope")
    require(authorization["other_candidate_authorized"] is False, "Another candidate entered scope")
    require(authorization["final_event_access_authorized"] is False, "Final-event access entered scope")
    require(authorization["one_seed_keep_allowed"] is False, "One seed could produce KEEP")

    require(TIMING_REPORT.is_file(), "R256 timing report is missing")
    require(sha256_file(TIMING_REPORT) == TIMING_REPORT_SHA256, "R256 timing report changed")
    timing = json.loads(TIMING_REPORT.read_text(encoding="utf-8"))
    require(timing["status"] == "PASS", "R256 timing did not pass")
    require(timing["complete_timing_epochs"] == 1, "R256 timing epoch count changed")
    require(timing["projected_30_epoch_minutes"] == 192.7345, "R256 timing projection changed")
    require(timing["projected_30_epoch_minutes"] <= config["cost"]["hard_stop_above_minutes"], "R256 exceeds hard stop")
    require(timing["metrics_extracted_to_timing_report"] is False, "Timing metrics were extracted")
    require(timing["metrics_interpreted"] is False, "Timing metrics were interpreted")
    require(all(timing["checks"].values()), "An R256 timing safety check failed")

    current = state["current_candidate"]
    require(current["logical_id"] == CANDIDATE_ID, "R256 is not the current candidate")
    require(
        state["status"]
        == "P06_R256_SCIENTIFIC_SEED17_AUTHORIZED_NOT_STARTED_PARALLEL_M10_R160_RUNNING_ON_M2",
        "Shared R256 authorization state changed",
    )
    require(current["scientific_training_authorized"] is True, "Shared state does not authorize science")
    require(current["scientific_authorization_consumed"] is False, "Shared authorization was consumed")
    require(current["allowed_scientific_epochs"] == EPOCHS, "Shared epoch authorization changed")
    require(current["allowed_scientific_seed"] == SEED, "Shared seed authorization changed")
    require(current["later_seeds_authorized"] is False, "Shared state authorized later seeds")
    require(current["repeat_authorized"] is False, "Shared state authorized repetition")
    require(state["next_candidate_locked_until_current_closure"] is True, "Next candidate is unlocked")
    require(state["next_candidate_locked_until_miguel_review"] is True, "Review gate is unlocked")
    validate_existing_output_state()
    return config


def build_run_config(candidate: dict[str, Any]) -> dict[str, Any]:
    baseline = yolo_baseline.load_config(BASELINE_CONFIG)
    run = copy.deepcopy(baseline)
    run.pop("completion", None)
    expected = candidate["dataset"]["expected_counts"]
    run.update(
        {
            "experiment_id": CANDIDATE_ID,
            "run_id": RUN_ID,
            "phase": 11,
            "status": "SCIENTIFIC_SEED17_IN_PROGRESS",
            "dataset_id": candidate["dataset_variant_id"],
            "dataset_summary": candidate["dataset"]["dataset_summary"],
            "materialized_manifest": candidate["dataset"]["materialized_manifest"],
            "dataset_yaml": candidate["dataset"]["dataset_yaml"],
            "expected_dataset_sha256": candidate["dataset"]["expected_dataset_sha256"],
            "expected_effective_assignment_sha256": candidate["dataset"]["expected_effective_assignment_sha256"],
            "expected_materialized_manifest_sha256": candidate["dataset"]["expected_materialized_manifest_sha256"],
            "expected_counts": {
                "train": expected["train"],
                "validation": expected["validation"],
                "total": expected["total"],
                "sources": expected["sources"],
                "validation_source_class_cells": expected["validation_source_class_cells"],
            },
            "output_root": str(OUTPUT_ROOT),
            "sanitized_report_root": str(REPORT_ROOT),
            "phase11_screen": {
                "candidate_id": CANDIDATE_ID,
                "dataset_variant_id": DATASET_VARIANT_ID,
                "family": "UAV-P06",
                "primary_control": "Y8-UAV-B00",
                "secondary_control": "Y8-UAV-R160",
                "changed_variable_vs_b00": "input resolution 96 to 256 pixels",
                "changed_variable_vs_r160": "input resolution 160 to 256 pixels",
                "geometry": "original_polygon_0pct",
                "context_margin_fraction": 0.0,
                "seed": SEED,
                "decision_label": "PENDING_SCIENTIFIC_EVALUATION",
                "keep_allowed": False,
                "seeds_29_and_43_authorized": False,
                "repeat_authorized": False,
                "next_candidate_preparation_authorized": False,
            },
        }
    )
    run["training"]["imgsz"] = 256
    run["training"]["epochs"] = EPOCHS
    run["training"]["seed"] = SEED
    run["training"]["run_name"] = RUN_ID
    validate_run_config(run, baseline)
    return run


def validate_run_config(run: dict[str, Any], baseline: dict[str, Any]) -> None:
    for key in ("weights", "environment", "evaluation", "final_event_seal", "protocol_id"):
        require(run[key] == baseline[key], f"B00 control changed: {key}")
    require(run["training"]["imgsz"] == 256, "Scientific input is not 256px")
    require(run["training"]["epochs"] == EPOCHS, "Scientific run must use 30 epochs")
    require(run["training"]["seed"] == SEED, "Scientific seed changed")
    require(run["training"]["batch"] == 16, "Batch changed")
    require(run["training"]["workers"] == 0, "Worker policy changed")
    require(run["training"]["amp"] is False, "AMP changed")
    require(run["training"]["deterministic"] is True, "Determinism changed")
    require(run["training"]["patience"] == 0, "Early stopping entered science")
    require(run["training"]["save_period"] == 1, "Checkpoint schedule changed")
    require(yolo_baseline.augmentation_profile(run) is None, "A phase-11 transform entered R256")
    require(yolo_baseline.training_uses_zero_augmentation(run), "Augmentation entered R256")
    require(run["phase11_screen"]["keep_allowed"] is False, "One seed could produce KEEP")
    require(run["phase11_screen"]["seeds_29_and_43_authorized"] is False, "Later seeds entered science")


def validate_inputs(candidate: dict[str, Any]) -> dict[str, Any]:
    run = build_run_config(candidate)
    rows, input_audit = yolo_baseline.validate_inputs(run)
    environment = yolo_baseline.environment_record(run)
    yolo_baseline.validate_environment(run, environment)
    require(input_audit["total"] == 3242, "Full R256 population was not selected")
    require(input_audit["counts"] == {"TRAIN": 2270, "VALIDATION": 972}, "Split changed")
    require(input_audit["zero_augmentation"] is True, "Augmentation entered science")
    require(input_audit["final_event_audit"]["sealed_references"] == 0, "Final event entered science")
    require(input_audit["source_data_reads_from_final_event"] == 0, "Final-event source was read")
    for row in rows:
        require(int(row["width"]) == 256 and int(row["height"]) == 256, "A row is not 256x256")
        require(row["variant_id"] == DATASET_VARIANT_ID, "A row belongs to another variant")
        require(row["geometry_variant"] == "original_polygon_0pct", "A row changed geometry")
        require(float(row["context_margin_fraction"]) == 0.0, "A row contains context margin")
    return {"run_config": run, "rows": rows, "input_audit": input_audit, "environment": environment}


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


def sanitized_metrics(summary: dict[str, Any]) -> dict[str, Any]:
    pooled = summary["pooled_metrics"]
    sources = {name: values["macro_f1"] for name, values in summary["metrics_by_source"].items()}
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


def metric_deltas(candidate: dict[str, Any], control: dict[str, Any]) -> dict[str, Any]:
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
    deltas = {key: candidate[key] - control[key] for key in scalar_keys}
    deltas["source_macro_f1"] = {
        source: candidate["source_macro_f1"][source] - control["source_macro_f1"][source]
        for source in sorted(control["source_macro_f1"])
    }
    deltas["class_recall"] = {
        name: candidate["class_metrics"][name]["recall"] - control["class_metrics"][name]["recall"]
        for name in sorted(control["class_metrics"])
    }
    deltas["class_f1"] = {
        name: candidate["class_metrics"][name]["f1"] - control["class_metrics"][name]["f1"]
        for name in sorted(control["class_metrics"])
    }
    return deltas


def filtered_checkpoint(summary: dict[str, Any]) -> dict[str, Any]:
    selected = summary["selected_checkpoint"]
    return {
        "epoch": selected["epoch"],
        "confidence_threshold": selected["confidence_threshold"],
        "sha256": selected["sha256"],
        "ultralytics_best_pt_used_for_selection": selected["ultralytics_best_pt_used_for_selection"],
    }


def compare_controls(summary: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    variability = json.loads(BASELINE_VARIABILITY.read_text(encoding="utf-8"))
    candidate = candidate_metrics(summary)
    b00 = sanitized_metrics(json.loads(B00_SUMMARY.read_text(encoding="utf-8")))
    r160 = sanitized_metrics(json.loads(R160_SUMMARY.read_text(encoding="utf-8")))
    b00_deltas = metric_deltas(candidate, b00)
    r160_deltas = metric_deltas(candidate, r160)
    boundaries = variability["decision_boundaries"]
    boundary = boundaries["strong_improvement_equal_source_macro_f1_delta_strictly_greater_than"]
    source_deltas = b00_deltas["source_macro_f1"]
    all_scientific_checks = all(summary["checks"].values())
    strong_checks = {
        "equal_source_delta_strictly_above_boundary": b00_deltas["equal_source_macro_f1"] > boundary,
        "at_least_three_nonnegative_sources": sum(value >= 0.0 for value in source_deltas.values())
        >= boundaries["minimum_nonnegative_source_count_for_strong_improvement"],
        "major_recall_drop_within_0p05": b00_deltas["major_recall"]
        >= -boundaries["maximum_major_recall_drop"],
        "destroyed_recall_drop_within_0p05": b00_deltas["destroyed_recall"]
        >= -boundaries["maximum_destroyed_recall_drop"],
        "all_scientific_checks_pass": all_scientific_checks,
    }
    reject_checks = {
        "equal_source_delta_strictly_below_negative_boundary": b00_deltas["equal_source_macro_f1"] < -boundary,
        "major_recall_does_not_improve_by_0p05": b00_deltas["major_recall"] < 0.05,
        "destroyed_recall_does_not_improve_by_0p05": b00_deltas["destroyed_recall"] < 0.05,
        "dangerous_false_negatives_do_not_decrease": b00_deltas["dangerous_false_negative_count"] >= 0,
        "all_scientific_checks_pass": all_scientific_checks,
    }
    if all(strong_checks.values()):
        decision = "NEEDS FULL DATA — STRONG IMPROVEMENT"
    elif all(reject_checks.values()):
        decision = "REJECT"
    else:
        decision = "NEEDS FULL DATA — INCONCLUSIVE"

    common = {
        "status": "PASS",
        "candidate_id": CANDIDATE_ID,
        "dataset_variant_id": DATASET_VARIANT_ID,
        "seed": SEED,
        "input_size": 256,
        "context_margin_fraction": 0.0,
        "candidate_metrics": candidate,
        "selected_checkpoint": filtered_checkpoint(summary),
        "scientific_checks": summary["checks"],
        "keep_allowed": False,
        "seeds_29_and_43_authorized": False,
        "repeat_authorized": False,
        "claim_boundary": "within-source development validation only",
        "final_event": {"name": "Hurricane Laura", "references": 0, "source_reads": 0, "status": "SEALED"},
        "parallel_m10_r160_job_touched": False,
    }
    primary = copy.deepcopy(common)
    primary.update(
        {
            "control": "Y8-UAV-B00",
            "control_input_size": 96,
            "single_changed_variable": "input resolution 96 to 256 pixels",
            "decision": decision,
            "candidate_minus_control": b00_deltas,
            "decision_boundary": boundary,
            "strong_improvement_checks": strong_checks,
            "large_deterioration_reject_checks": reject_checks,
            "historical_small_cnn_decision": "REJECT larger inputs",
            "next_gate": "CLOSE_R256_SEED17_WITH_MIGUEL_BEFORE_ANY_LATER_SEED_OR_CANDIDATE",
        }
    )
    secondary = copy.deepcopy(common)
    secondary.update(
        {
            "control": "Y8-UAV-R160",
            "control_input_size": 160,
            "single_changed_variable": "input resolution 160 to 256 pixels",
            "purpose": "secondary incremental-resolution reading only",
            "candidate_minus_control": r160_deltas,
            "formal_decision_source": "comparison_to_b00_seed17.json",
            "decision": "DESCRIPTIVE_ONLY_PENDING_PRIMARY_OWNER_REVIEW",
        }
    )
    return primary, secondary


def write_state(status: str, consumed: bool, completed: bool, result: dict[str, Any] | None = None) -> None:
    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    current = state["current_candidate"]
    require(current["logical_id"] == CANDIDATE_ID, "Shared candidate changed during R256 run")
    state["status"] = status
    current["scientific_authorization_consumed"] = consumed
    current["scientific_training_completed"] = completed
    if result is not None:
        current["scientific_result"] = result
        current["next_gate"] = "CLOSE_R256_SEED17_WITH_MIGUEL_BEFORE_ANY_LATER_SEED_OR_CANDIDATE"
    STATE_PATH.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")


def consume_authorization(config_path: Path, candidate: dict[str, Any]) -> None:
    candidate["scientific_authorization_consumed"] = True
    candidate["status"] = "SCIENTIFIC_SEED17_IN_PROGRESS_AUTHORIZATION_CONSUMED"
    config_path.write_text(json.dumps(candidate, indent=2) + "\n", encoding="utf-8")
    write_state(
        "P06_R256_SCIENTIFIC_SEED17_IN_PROGRESS_AUTHORIZATION_CONSUMED_PARALLEL_M10_R160_RUNNING_ON_M2",
        consumed=True,
        completed=False,
    )


def complete_authorization(
    config_path: Path, candidate: dict[str, Any], result: dict[str, Any]
) -> None:
    candidate["scientific_authorization_consumed"] = True
    candidate["scientific_training_completed"] = True
    candidate["completed_scientific_seeds"] = [SEED]
    candidate["scientific_result"] = result
    candidate["status"] = "SCIENTIFIC_SEED17_COMPLETE_WAITING_MIGUEL_REVIEW"
    config_path.write_text(json.dumps(candidate, indent=2) + "\n", encoding="utf-8")
    write_state(
        "P06_R256_SCIENTIFIC_SEED17_COMPLETE_WAITING_MIGUEL_REVIEW_PARALLEL_M10_R160_RUNNING_ON_M2",
        consumed=True,
        completed=True,
        result=result,
    )


def run_scientific(config_path: Path, candidate: dict[str, Any]) -> dict[str, Any]:
    validated = validate_inputs(candidate)
    run = validated["run_config"]
    rows = validated["rows"]
    input_audit = validated["input_audit"]
    environment = validated["environment"]
    consume_authorization(config_path, candidate)

    OUTPUT_ROOT.mkdir(parents=True)
    yolo_baseline.write_json(OUTPUT_ROOT / "authorization_snapshot.json", candidate["scientific_authorization"])
    yolo_baseline.write_json(OUTPUT_ROOT / "input_audit.json", input_audit)
    yolo_baseline.write_json(OUTPUT_ROOT / "resolved_scientific_config.json", run)
    yolo_baseline.write_json(OUTPUT_ROOT / "environment.json", environment)
    training = yolo_baseline.run_training(run, OUTPUT_ROOT, input_audit)
    summary = yolo_baseline.run_evaluation(run, OUTPUT_ROOT, rows, input_audit, training)
    summary["phase11_screen"] = copy.deepcopy(run["phase11_screen"])
    yolo_baseline.write_json(OUTPUT_ROOT / "summary.json", summary)
    yolo_baseline.write_json(REPORT_ROOT / "summary.json", yolo_baseline.sanitized_summary(summary))

    primary, secondary = compare_controls(summary)
    yolo_baseline.write_json(OUTPUT_ROOT / "comparison_to_b00_seed17.json", primary)
    yolo_baseline.write_json(OUTPUT_ROOT / "comparison_to_r160_seed17.json", secondary)
    yolo_baseline.write_json(REPORT_ROOT / "comparison_to_b00_seed17.json", primary)
    yolo_baseline.write_json(REPORT_ROOT / "comparison_to_r160_seed17.json", secondary)

    b00_deltas = primary["candidate_minus_control"]
    r160_deltas = secondary["candidate_minus_control"]
    result = {
        "status": "PASS",
        "candidate_id": CANDIDATE_ID,
        "dataset_variant_id": DATASET_VARIANT_ID,
        "seed": SEED,
        "scientific_epochs_completed": training["epochs_completed"],
        "decision": primary["decision"],
        "keep_allowed": False,
        "selected_epoch": primary["selected_checkpoint"]["epoch"],
        "selected_confidence_threshold": primary["selected_checkpoint"]["confidence_threshold"],
        "equal_source_macro_f1": primary["candidate_metrics"]["equal_source_macro_f1"],
        "equal_source_macro_f1_delta_vs_b00": b00_deltas["equal_source_macro_f1"],
        "equal_source_macro_f1_delta_vs_r160": r160_deltas["equal_source_macro_f1"],
        "pooled_macro_f1_delta_vs_b00": b00_deltas["pooled_macro_f1"],
        "pooled_macro_f1_delta_vs_r160": r160_deltas["pooled_macro_f1"],
        "major_recall_delta_vs_b00": b00_deltas["major_recall"],
        "destroyed_recall_delta_vs_b00": b00_deltas["destroyed_recall"],
        "dangerous_false_negative_delta_vs_b00": b00_deltas["dangerous_false_negative_count"],
        "nonnegative_source_count_vs_b00": sum(
            value >= 0.0 for value in b00_deltas["source_macro_f1"].values()
        ),
        "all_scientific_checks_pass": all(summary["checks"].values()),
        "scientific_authorization_consumed": True,
        "seeds_29_and_43_authorized": False,
        "repeat_authorized": False,
        "parallel_m10_r160_job_touched": False,
        "laura_references": 0,
        "laura_source_reads": 0,
        "summary_report": (REPORT_ROOT / "summary.json").relative_to(ROOT).as_posix(),
        "summary_report_sha256": sha256_file(REPORT_ROOT / "summary.json"),
        "primary_comparison_report": (REPORT_ROOT / "comparison_to_b00_seed17.json").relative_to(ROOT).as_posix(),
        "primary_comparison_report_sha256": sha256_file(REPORT_ROOT / "comparison_to_b00_seed17.json"),
        "secondary_comparison_report": (REPORT_ROOT / "comparison_to_r160_seed17.json").relative_to(ROOT).as_posix(),
        "secondary_comparison_report_sha256": sha256_file(REPORT_ROOT / "comparison_to_r160_seed17.json"),
        "next_gate": "CLOSE_R256_SEED17_WITH_MIGUEL_BEFORE_ANY_LATER_SEED_OR_CANDIDATE",
    }
    complete_authorization(config_path, candidate, result)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--stage", choices=("validate", "all"), default="validate")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    candidate = load_candidate(args.config)
    if args.stage == "validate":
        validated = validate_inputs(candidate)
        result = {
            "status": "PASS",
            "candidate_id": CANDIDATE_ID,
            "dataset_variant_id": DATASET_VARIANT_ID,
            "samples": validated["input_audit"]["total"],
            "train": validated["input_audit"]["counts"]["TRAIN"],
            "validation": validated["input_audit"]["counts"]["VALIDATION"],
            "input_size": 256,
            "context_margin_fraction": 0.0,
            "epochs_started": 0,
            "model_loaded": False,
            "scientific_epochs_authorized": EPOCHS,
            "seed_authorized": SEED,
            "seeds_29_and_43_authorized": False,
            "repeat_authorized": False,
            "next_candidate_preparation_authorized": False,
            "parallel_m10_r160_job_touched": False,
            "laura_references": 0,
            "laura_source_reads": 0,
            "next_gate": "RUN_EXACTLY_ONCE_WITH_STAGE_ALL",
        }
        logger.info("R256_SCIENTIFIC_PREFLIGHT_BEGIN")
        logger.info(json.dumps(result, indent=2, sort_keys=True))
        logger.info("R256_SCIENTIFIC_PREFLIGHT_END")
        return
    result = run_scientific(args.config, candidate)
    logger.info("R256_SCIENTIFIC_HANDOFF_BEGIN")
    logger.info(json.dumps(result, indent=2, sort_keys=True))
    logger.info("R256_SCIENTIFIC_HANDOFF_END")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        failure = {
            "status": "FAIL",
            "candidate_id": CANDIDATE_ID,
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "rerun_authorized": False,
            "instruction": "DO_NOT_RERUN_RETURN_THIS_BLOCK",
        }
        logger.error("R256_SCIENTIFIC_FAILURE_HANDOFF_BEGIN")
        logger.error(json.dumps(failure, indent=2, sort_keys=True))
        logger.error("R256_SCIENTIFIC_FAILURE_HANDOFF_END")
        raise
