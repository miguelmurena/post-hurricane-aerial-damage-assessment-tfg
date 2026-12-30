#!/usr/bin/env python3
"""Validate and run the one authorized timing epoch for Y8-UAV-P06-R256.

This runner is deliberately timing-only: seed 17, one epoch, 256px, margin
zero. Ultralytics may print quality metrics to the terminal automatically, but
the runner does not extract, store, compare or interpret them.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from uavdamage._logging import get_logger
from uavdamage._paths import ROOT
from uavdamage.experiments.yolo import run_yolov8_uav_phase9_baseline as yolo_baseline

logger = get_logger(__name__)

shared = yolo_baseline  # Historical module alias.


DEFAULT_CONFIG = ROOT / "configs/yolov8_uav_phase11_p06_r256.json"
CANDIDATE_ID = "Y8-UAV-P06-R256"
DATASET_VARIANT_ID = "Y8-UAV-R256"
RUN_ID = "Y8-UAV-P06-R256__timing__seed17"
TIMING_ROOT = ROOT / "outputs/local_context/yolov8_uav_phase11_p06_r256/timing/repeat_01"
SANITIZED_REPORT = ROOT / "reports/yolov8_uav/Y8-UAV-P06-R256/timing_epoch.json"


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


def load_candidate(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    require(config["candidate_id"] == CANDIDATE_ID, "Runner is restricted to R256")
    require(config["dataset_variant_id"] == DATASET_VARIANT_ID, "R256 dataset ID changed")
    require(config["control"] == "Y8-UAV-B00", "The resolution-only control changed")
    require(config["protocol_id"] == "Y8-UAV-PROTOCOL-v1", "Protocol changed")
    require(config["status"] == "TIMING_EPOCH_AUTHORIZED_NOT_STARTED", "R256 is not at the timing gate")
    require(config["authorization"]["approved_by"] == "Miguel", "Owner authorization is missing")
    require(config["authorization"]["parallel_execution_authorized"] is True, "Parallel exception is missing")
    require(config["variant"]["input_size"] == 256, "R256 input size changed")
    require(config["variant"]["context_margin_fraction"] == 0.0, "A context margin entered R256")
    require(config["variant"]["geometry"] == "original_polygon_0pct", "R256 geometry changed")
    require(config["timing_epoch_authorized"] is True, "Timing epoch is not authorized")
    require(config["timing_epoch_completed"] is False, "Timing epoch is already complete")
    require(config["timing_authorization_consumed"] is False, "Timing authorization was consumed")
    require(config["timing_seed"] == 17, "Authorized timing seed changed")
    require(config["allowed_timing_epochs"] == 1, "Timing epoch limit changed")
    require(config["candidate_metrics_may_be_viewed"] is False, "Timing metrics may not be viewed")
    require(config["scientific_training_authorized"] is False, "Scientific training entered timing")
    require(config["next_candidate_preparation_authorized"] is False, "Another candidate entered scope")
    require(config["final_event_must_remain_sealed"] is True, "Final-event seal changed")
    require(config["dataset"]["materialized"] is True, "R256 dataset is not materialized")
    return config


def build_timing_config(config: dict[str, Any]) -> dict[str, Any]:
    baseline = yolo_baseline.load_config(project_path(config["baseline_config"]))
    run = json.loads(json.dumps(baseline))
    run.pop("completion", None)
    expected = config["dataset"]["expected_counts"]
    run.update(
        {
            "experiment_id": CANDIDATE_ID,
            "run_id": RUN_ID,
            "phase": 11,
            "status": "TIMING_ONLY",
            "dataset_id": config["dataset_variant_id"],
            "dataset_summary": config["dataset"]["dataset_summary"],
            "materialized_manifest": config["dataset"]["materialized_manifest"],
            "dataset_yaml": config["dataset"]["dataset_yaml"],
            "expected_dataset_sha256": config["dataset"]["expected_dataset_sha256"],
            "expected_effective_assignment_sha256": config["dataset"]["expected_effective_assignment_sha256"],
            "expected_materialized_manifest_sha256": config["dataset"]["expected_materialized_manifest_sha256"],
            "expected_counts": {
                "train": expected["train"],
                "validation": expected["validation"],
                "total": expected["total"],
                "sources": expected["sources"],
                "validation_source_class_cells": expected["validation_source_class_cells"],
            },
            "output_root": str(TIMING_ROOT),
            "sanitized_report_root": str(SANITIZED_REPORT.parent),
            "phase11_candidate": {
                "purpose": "TIMING_ONLY",
                "control": "Y8-UAV-B00",
                "candidate_type": "RESOLUTION_ONLY",
                "changed_variable": "input resolution 96 to 256 pixels",
                "context_margin_fraction": 0.0,
                "metrics_used_for_scientific_selection": False,
                "model_metrics_prohibited": True,
                "scientific_training_authorized": False,
                "parallel_m10_r160_job_untouched": True,
            },
        }
    )
    run["training"]["imgsz"] = 256
    run["training"]["seed"] = 17
    run["training"]["epochs"] = 1
    run["training"]["run_name"] = RUN_ID
    validate_timing_config(run, baseline)
    return run


def validate_timing_config(run: dict[str, Any], baseline: dict[str, Any]) -> None:
    for key in ("weights", "environment", "evaluation", "final_event_seal", "protocol_id"):
        require(run[key] == baseline[key], f"Control changed: {key}")
    require(run["training"]["imgsz"] == 256, "Timing input is not 256px")
    require(run["training"]["epochs"] == 1, "Timing must run exactly one epoch")
    require(run["training"]["seed"] == 17, "Timing seed changed")
    require(run["training"]["batch"] == 16, "Batch changed")
    require(run["training"]["workers"] == 0, "Worker policy changed")
    require(run["training"]["amp"] is False, "AMP changed")
    require(run["training"]["deterministic"] is True, "Determinism changed")
    require(run["training"]["patience"] == 0, "Early stopping entered timing")
    require(run["training"]["save_period"] == 1, "Checkpoint policy changed")
    require(yolo_baseline.augmentation_profile(run) is None, "A phase-11 transform entered R256")
    require(yolo_baseline.training_uses_zero_augmentation(run), "Augmentation entered R256")


def validate_r256_dataset(config: dict[str, Any], run: dict[str, Any]) -> dict[str, Any]:
    summary_path = project_path(config["dataset"]["dataset_summary"])
    manifest_path = project_path(config["dataset"]["materialized_manifest"])
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    require(summary["status"] == "PASS", "R256 materialization did not pass")
    require(summary["variant"]["variant_id"] == DATASET_VARIANT_ID, "Wrong materialized variant")
    require(summary["variant"]["input_size"] == 256, "Materialized canvas is not 256px")
    require(summary["variant"]["context_margin_fraction"] == 0.0, "Materialized R256 has a margin")
    require(summary["variant"]["geometry"] == "original_polygon_0pct", "Materialized geometry changed")
    require(
        summary["core_dataset_fingerprint_sha256"] == config["dataset"]["expected_dataset_sha256"],
        "Dataset fingerprint changed",
    )
    require(
        summary["effective_assignment_fingerprint_sha256"]
        == config["dataset"]["expected_effective_assignment_sha256"],
        "Effective assignment changed",
    )
    require(
        sha256_file(manifest_path) == config["dataset"]["expected_materialized_manifest_sha256"],
        "Manifest fingerprint changed",
    )
    require(all(summary["checks"].values()), "An R256 materialization check is no longer passing")

    rows, input_audit = yolo_baseline.validate_inputs(run)
    require(len(rows) == 3242, "R256 did not select the full population")
    require(input_audit["counts"] == {"TRAIN": 2270, "VALIDATION": 972}, "R256 split changed")
    require(input_audit["zero_augmentation"] is True, "Augmentation entered R256")
    require(input_audit["final_event_audit"]["sealed_references"] == 0, "Final event entered R256")
    require(input_audit["source_data_reads_from_final_event"] == 0, "Final-event source was read")

    role_counts = Counter(row["future_split"] for row in rows)
    for row in rows:
        require(int(row["width"]) == 256 and int(row["height"]) == 256, "A row is not 256x256")
        require(row["variant_id"] == DATASET_VARIANT_ID, "A row belongs to another variant")
        require(row["geometry_variant"] == "original_polygon_0pct", "A row changed geometry")
        require(float(row["context_margin_fraction"]) == 0.0, "A row contains context margin")
    require(role_counts == {"TRAIN": 2270, "VALIDATION": 972}, "R256 role counts changed")
    return input_audit


def validate_only(config: dict[str, Any]) -> dict[str, Any]:
    run = build_timing_config(config)
    input_audit = validate_r256_dataset(config, run)
    environment = yolo_baseline.environment_record(run)
    yolo_baseline.validate_environment(run, environment)
    return {"run_config": run, "input_audit": input_audit, "environment": environment}


def timing_band(projected_minutes: float, config: dict[str, Any]) -> str:
    policy = config["cost"]
    if projected_minutes < float(policy["target_minutes"]):
        return "WITHIN_TARGET"
    if projected_minutes <= float(policy["hard_stop_above_minutes"]):
        return "REQUIRES_SEPARATE_SCIENTIFIC_RUN_AUTHORIZATION"
    return "HARD_STOP_ABOVE_FOUR_HOURS"


def read_epoch_seconds(path: Path) -> float:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    require(len(rows) == 1, "Timing results must contain exactly one epoch")
    normalized = {key.strip(): value for key, value in rows[0].items()}
    require("time" in normalized, "Timing result has no time column")
    return float(normalized["time"])


def run_timing(config_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    require(not SANITIZED_REPORT.exists(), f"Refusing to overwrite or repeat timing report: {SANITIZED_REPORT}")
    if TIMING_ROOT.exists():
        allowed = {
            "authorization_snapshot.json",
            "environment.json",
            "input_audit.json",
            "resolved_timing_config.json",
        }
        existing = {
            path.relative_to(TIMING_ROOT).as_posix()
            for path in TIMING_ROOT.rglob("*")
            if path.is_file()
        }
        require(
            existing <= allowed
            and not (TIMING_ROOT / "training").exists()
            and not (TIMING_ROOT / "result.json").exists(),
            f"Refusing to overwrite or repeat timing: {TIMING_ROOT}",
        )

    validated = validate_only(config)
    run = validated["run_config"]
    input_audit = validated["input_audit"]
    environment = validated["environment"]
    TIMING_ROOT.mkdir(parents=True, exist_ok=True)
    yolo_baseline.write_json(
        TIMING_ROOT / "authorization_snapshot.json",
        {
            "approved_by": config["authorization"]["approved_by"],
            "approval_date": config["authorization"]["approval_date"],
            "authorized_scope": config["authorization"]["scope"],
            "parallel_execution_scope": config["authorization"]["parallel_execution_scope"],
            "timing_seed": 17,
            "allowed_timing_epochs": 1,
            "metrics_prohibited": True,
            "scientific_training_authorized": False,
            "next_candidate_preparation_authorized": False,
        },
    )
    yolo_baseline.write_json(TIMING_ROOT / "input_audit.json", input_audit)
    yolo_baseline.write_json(TIMING_ROOT / "resolved_timing_config.json", run)
    yolo_baseline.write_json(TIMING_ROOT / "environment.json", environment)

    training = yolo_baseline.run_training(run, TIMING_ROOT, input_audit)
    epoch_seconds = read_epoch_seconds(Path(training["results_csv"]))
    projected_minutes = epoch_seconds * 30.0 / 60.0
    band = timing_band(projected_minutes, config)
    next_gate = (
        "HARD_STOP_DO_NOT_AUTHORIZE_SCIENTIFIC_R256"
        if band == "HARD_STOP_ABOVE_FOUR_HOURS"
        else "REQUEST_SEPARATE_AUTHORIZATION_BEFORE_ANY_30_EPOCH_R256_SCIENTIFIC_RUN"
    )
    result = {
        "status": "PASS",
        "candidate_id": CANDIDATE_ID,
        "dataset_variant_id": DATASET_VARIANT_ID,
        "control": "Y8-UAV-B00",
        "purpose": "one-epoch timing only",
        "seed": 17,
        "input_size": 256,
        "context_margin_fraction": 0.0,
        "complete_timing_epochs": 1,
        "measured_epoch_seconds_including_validation_and_checkpoint": epoch_seconds,
        "observed_one_epoch_total_wall_seconds": training["timing"]["total_wall_seconds"],
        "projected_30_epoch_minutes": projected_minutes,
        "time_band": band,
        "metrics_used_for_scientific_selection": False,
        "model_metrics_prohibited": True,
        "trainer_console_auto_emitted_metrics": True,
        "metrics_extracted_to_timing_report": False,
        "metrics_interpreted": False,
        "scientific_training_completed": False,
        "parallel_m10_r160_job_touched": False,
        "training_completion": training,
        "checks": {
            "same_initial_weights": True,
            "same_seed_17": True,
            "same_full_population": input_audit["total"] == 3242,
            "same_train_validation_roles": input_audit["counts"] == {"TRAIN": 2270, "VALIDATION": 972},
            "resolution_is_256": True,
            "context_margin_is_zero": True,
            "one_epoch_only": training["epochs_completed"] == 1,
            "one_checkpoint_written": training["epoch_checkpoint_count"] == 1,
            "zero_augmentation": training["zero_augmentation"],
            "metrics_not_used_for_selection": True,
            "zero_final_event_references": input_audit["final_event_audit"]["sealed_references"] == 0,
            "zero_final_event_source_reads": input_audit["source_data_reads_from_final_event"] == 0,
            "scientific_training_not_run": True,
            "parallel_m10_r160_job_untouched": True,
        },
        "next_gate": next_gate,
    }
    require(all(result["checks"].values()), "An R256 timing safety check failed")
    yolo_baseline.write_json(TIMING_ROOT / "result.json", result)
    sanitized = {key: value for key, value in result.items() if key != "training_completion"}
    yolo_baseline.write_json(SANITIZED_REPORT, sanitized)

    config["timing_epoch_completed"] = True
    config["timing_authorization_consumed"] = True
    config["status"] = "TIMING_EPOCH_COMPLETE_WAITING_MIGUEL_TIME_REVIEW"
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return sanitized


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--stage", choices=("validate", "timing"), default="validate")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_candidate(args.config)
    if args.stage == "validate":
        validated = validate_only(config)
        logger.info(
            json.dumps(
                {
                    "status": "PASS",
                    "candidate_id": CANDIDATE_ID,
                    "dataset_variant_id": DATASET_VARIANT_ID,
                    "samples": validated["input_audit"]["total"],
                    "train": validated["input_audit"]["counts"]["TRAIN"],
                    "validation": validated["input_audit"]["counts"]["VALIDATION"],
                    "input_size": 256,
                    "context_margin_fraction": 0.0,
                    "epochs_started": 0,
                    "scientific_training_authorized": False,
                    "next_gate": "RUN_EXACTLY_ONE_AUTHORIZED_TIMING_EPOCH",
                },
                indent=2,
                sort_keys=True,
            )
        )
        return

    result = run_timing(args.config, config)
    handoff = {
        "status": result["status"],
        "candidate_id": CANDIDATE_ID,
        "dataset_variant_id": DATASET_VARIANT_ID,
        "complete_timing_epochs": result["complete_timing_epochs"],
        "measured_epoch_seconds": result["measured_epoch_seconds_including_validation_and_checkpoint"],
        "observed_total_wall_seconds": result["observed_one_epoch_total_wall_seconds"],
        "projected_30_epoch_minutes": result["projected_30_epoch_minutes"],
        "time_band": result["time_band"],
        "input_size": result["input_size"],
        "context_margin_fraction": result["context_margin_fraction"],
        "one_epoch_only": result["checks"]["one_epoch_only"],
        "same_full_population": result["checks"]["same_full_population"],
        "metrics_extracted_or_interpreted": False,
        "scientific_training_completed": False,
        "parallel_m10_r160_job_touched": False,
        "laura_references": 0,
        "laura_source_reads": 0,
        "report": SANITIZED_REPORT.relative_to(ROOT).as_posix(),
        "report_sha256": sha256_file(SANITIZED_REPORT),
        "next_gate": result["next_gate"],
    }
    logger.info("R256_TIMING_HANDOFF_BEGIN")
    logger.info(json.dumps(handoff, indent=2, sort_keys=True))
    logger.info("R256_TIMING_HANDOFF_END")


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
        logger.error("R256_TIMING_FAILURE_HANDOFF_BEGIN")
        logger.error(json.dumps(failure, indent=2, sort_keys=True))
        logger.error("R256_TIMING_FAILURE_HANDOFF_END")
        raise
