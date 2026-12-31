#!/usr/bin/env python3
"""Run the one authorized metric-blind timing epoch for P09 attenuated v2."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

from uavdamage._logging import get_logger
from uavdamage._paths import ROOT
from uavdamage.experiments.yolo import run_yolov8_uav_phase9_baseline as yolo_baseline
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
TIMING_ROOT = ROOT / "outputs/local_context/yolov8_uav_phase11_p09_attenuated/timing/repeat_01"
SANITIZED_REPORT = ROOT / "reports/yolov8_uav/Y8-UAV-P09-ATTENUATED/timing_epoch.json"
FAILURE_REPORT = ROOT / "reports/yolov8_uav/Y8-UAV-P09-ATTENUATED/timing_attempt_01_failure.json"
RUN_ID = "Y8-UAV-P09-ATTENUATED__timing__seed17"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_candidate(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    candidate = json.loads(path.read_text(encoding="utf-8"))
    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    current = state["current_candidate"]
    require(candidate["candidate_id"] == VARIANT_ID, "Timing is restricted to P09 attenuated")
    require(candidate["control"] == "Y8-UAV-B00", "P09 control changed")
    require(candidate["protocol_id"] == "Y8-UAV-PROTOCOL-v1", "Protocol changed")
    require(candidate["transform_protocol_version"] == PROTOCOL_VERSION, "P09 v2 changed")
    require(candidate["status"] == "TIMING_EPOCH_AUTHORIZED_NOT_STARTED", "P09 timing status changed")
    require(candidate["timing_epoch_authorized"] is True, "Timing epoch is not authorized")
    require(candidate["timing_epoch_completed"] is False, "Timing epoch is already complete")
    require(candidate["timing_authorization_consumed"] is False, "Timing authorization was consumed")
    require(candidate["allowed_timing_epochs"] == 1, "Timing epoch count changed")
    require(candidate["allowed_timing_seed"] == 17, "Timing seed changed")
    require(candidate["candidate_metrics_may_be_viewed"] is False, "Timing metrics were unlocked")
    require(candidate["scientific_training_authorized"] is False, "Scientific training entered timing")
    require(candidate["later_seed_authorized"] is False, "Another seed entered timing")
    require(candidate["repeat_authorized"] is False, "A repeat entered timing")
    require(candidate["next_candidate_preparation_authorized"] is False, "Another candidate entered timing")
    authorization = candidate["timing_authorization"]
    require(authorization["approved_by"] == "Miguel", "Owner authorization is missing")
    require(authorization["epochs"] == 1 and authorization["seed"] == 17, "Authorization changed")
    require(authorization["train_samples"] == 2270, "Authorized TRAIN count changed")
    require(authorization["validation_samples"] == 972, "Authorized VALIDATION count changed")
    require(authorization["metrics_prohibited"] is True, "Timing metrics are not prohibited")
    require(authorization["retry_authorized"] is False, "A timing retry was authorized")
    require(authorization["scientific_training_authorized"] is False, "Scientific training was authorized")
    require(authorization["other_seed_authorized"] is False, "Another seed was authorized")
    require(authorization["other_candidate_authorized"] is False, "Another candidate was authorized")
    require(authorization["final_event_access_authorized"] is False, "Final-event access was authorized")
    require(current["logical_id"] == VARIANT_ID, "P09 attenuated is not current")
    require(
        state["status"]
        == "P09_ATTENUATED_V2_TIMING_AUTHORIZED_NOT_STARTED_PARALLEL_M10_R160_PENDING_EXTERNAL_HANDOFF",
        "P09 timing state changed",
    )
    require(current["transform_protocol_version"] == PROTOCOL_VERSION, "State does not select P09 v2")
    require(current["timing_epoch_authorized"] is True, "State does not authorize timing")
    require(current["timing_epoch_completed"] is False, "State says timing is complete")
    require(current["timing_authorization_consumed"] is False, "State says timing was consumed")
    require(current["allowed_timing_epochs"] == 1, "State timing count changed")
    require(current["allowed_timing_seed"] == 17, "State timing seed changed")
    require(current["timing_metrics_prohibited"] is True, "State unlocked timing metrics")
    require(current["scientific_training_authorized"] is False, "State authorizes science")
    require(current["later_seed_authorized"] is False, "State authorizes another seed")
    require(current["repeat_authorized"] is False, "State authorizes a repeat")
    require(current["final_event_access_authorized"] is False, "State authorizes Laura")
    require(current["next_candidate_preparation_authorized"] is False, "State authorizes another candidate")
    require(state["next_candidate_locked_until_current_closure"] is True, "Next candidate is unlocked")
    validate_profile(candidate["profile"])

    static_report = project_path(candidate["audit"]["sanitized_report"])
    loader_report = project_path(candidate["audit"]["sanitized_loader_report"])
    require(static_report.is_file() and loader_report.is_file(), "P09 no-training evidence is missing")
    require(
        sha256_file(static_report) == candidate["no_training_result"]["report_sha256"],
        "P09 static report changed",
    )
    require(
        sha256_file(loader_report) == candidate["no_training_result"]["loader_report_sha256"],
        "P09 loader report changed",
    )
    static = json.loads(static_report.read_text(encoding="utf-8"))
    loader = json.loads(loader_report.read_text(encoding="utf-8"))
    require(
        static["status"] == "PASS_NO_TRAINING_GATES_NEEDS_TIMING_EPOCH_AUTHORIZATION", "P09 static gate changed"
    )
    require(loader["status"] == "PASS", "P09 loader gate changed")
    require(static["transform_protocol_version"] == PROTOCOL_VERSION, "P09 static evidence is not v2")
    require(loader["transform_protocol_version"] == PROTOCOL_VERSION, "P09 loader evidence is not v2")
    return candidate


def build_timing_config(candidate: dict[str, Any]) -> dict[str, Any]:
    baseline = yolo_baseline.load_config(BASELINE_CONFIG)
    run = copy.deepcopy(baseline)
    run.pop("completion", None)
    run.update(
        {
            "experiment_id": VARIANT_ID,
            "run_id": RUN_ID,
            "phase": 11,
            "status": "TIMING_ONLY_METRICS_PROHIBITED",
            "dataset_summary": candidate["dataset"]["dataset_summary"],
            "materialized_manifest": candidate["dataset"]["materialized_manifest"],
            "dataset_yaml": candidate["dataset"]["dataset_yaml"],
            "expected_dataset_sha256": candidate["dataset"]["expected_dataset_sha256"],
            "expected_effective_assignment_sha256": candidate["dataset"]["expected_effective_assignment_sha256"],
            "expected_materialized_manifest_sha256": candidate["dataset"]["expected_materialized_manifest_sha256"],
            "expected_counts": {
                "train": 2270,
                "validation": 972,
                "total": 3242,
                "sources": 5,
                "validation_source_class_cells": 20,
            },
            "output_root": str(TIMING_ROOT),
            "sanitized_report_root": str(SANITIZED_REPORT.parent),
            "phase11_augmentation": copy.deepcopy(candidate["profile"]),
            "phase11_candidate": {
                "purpose": "TIMING_ONLY",
                "control": "Y8-UAV-B00",
                "transform_protocol_version": PROTOCOL_VERSION,
                "metrics_used_for_scientific_selection": False,
                "model_metrics_prohibited": True,
                "scientific_training_authorized": False,
                "other_seed_authorized": False,
                "other_candidate_authorized": False,
                "final_event_access_authorized": False,
            },
        }
    )
    run["training"]["epochs"] = 1
    run["training"]["seed"] = 17
    run["training"]["run_name"] = RUN_ID
    validate_timing_config(candidate, baseline, run)
    return run


def validate_timing_config(candidate: dict[str, Any], baseline: dict[str, Any], run: dict[str, Any]) -> None:
    require(run["experiment_id"] == VARIANT_ID, "Unexpected timing candidate")
    require(run["phase"] == 11, "Timing phase changed")
    for key in ("weights", "environment", "evaluation", "final_event_seal", "protocol_id"):
        require(run[key] == baseline[key], f"B00 control changed: {key}")
    require(run["expected_counts"] == baseline["expected_counts"], "Population changed")
    training = run["training"]
    require(training["epochs"] == 1, "Timing must run exactly one epoch")
    require(training["imgsz"] == 96, "B00 input size changed")
    require(training["batch"] == 16, "B00 batch changed")
    require(training["seed"] == 17, "Timing seed changed")
    require(training["workers"] == 0, "Worker policy changed")
    require(training["amp"] is False, "AMP changed")
    require(training["deterministic"] is True, "Determinism changed")
    require(training["patience"] == 0, "Early stopping entered timing")
    require(training["save_period"] == 1, "Checkpoint policy changed")
    require(
        all(float(value) == 0.0 for value in training["augmentation"].values()),
        "Random augmentation entered timing",
    )
    require(run["phase11_augmentation"] == candidate["profile"], "P09 profile changed")
    require(
        yolo_baseline.augmentation_profile(run) == candidate["profile"],
        "Shared trainer did not register P09 v2",
    )
    require(run["phase11_candidate"]["model_metrics_prohibited"] is True, "Model metrics were unlocked")
    require(run["phase11_candidate"]["scientific_training_authorized"] is False, "Science was unlocked")


def validate_only(candidate: dict[str, Any]) -> dict[str, Any]:
    run = build_timing_config(candidate)
    rows, input_audit = yolo_baseline.validate_inputs(run)
    environment = yolo_baseline.environment_record(run)
    yolo_baseline.validate_environment(run, environment)
    require(len(rows) == 3242, "Full P09 population was not selected")
    require(input_audit["counts"] == {"TRAIN": 2270, "VALIDATION": 972}, "Split changed")
    require(input_audit["final_event_audit"]["sealed_references"] == 0, "Final event entered timing")
    require(input_audit["source_data_reads_from_final_event"] == 0, "Final-event source was read")
    return {"run_config": run, "input_audit": input_audit, "environment": environment}


def read_epoch_seconds_without_model_metrics(path: Path) -> float:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = [name.strip() for name in next(reader)]
        rows = list(reader)
    require(len(rows) == 1, "Timing results must contain exactly one epoch")
    require("time" in header, "Timing result has no time column")
    return float(rows[0][header.index("time")])


def timing_band(projected_minutes: float, candidate: dict[str, Any]) -> str:
    target = float(candidate["cost"]["target_minutes"])
    hard_stop = float(candidate["cost"]["hard_stop_above_minutes"])
    if projected_minutes < target:
        return "WITHIN_TARGET"
    if projected_minutes <= hard_stop:
        return "REQUIRES_SEPARATE_SCIENTIFIC_RUN_AUTHORIZATION"
    return "HARD_STOP_ABOVE_FOUR_HOURS"


def update_authorization_state(config_path: Path, candidate: dict[str, Any], status: str, completed: bool) -> None:
    candidate["timing_authorization_consumed"] = True
    candidate["timing_epoch_completed"] = completed
    candidate["status"] = status
    write_json(config_path, candidate)
    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    current = state["current_candidate"]
    current["timing_authorization_consumed"] = True
    current["timing_epoch_completed"] = completed
    state["status"] = f"P09_ATTENUATED_V2_{status}_PARALLEL_M10_R160_PENDING_EXTERNAL_HANDOFF"
    write_json(STATE_PATH, state)


def run_timing(config_path: Path, candidate: dict[str, Any]) -> dict[str, Any]:
    require(not SANITIZED_REPORT.exists(), f"Refusing to overwrite or repeat timing report: {SANITIZED_REPORT}")
    require(not FAILURE_REPORT.exists(), f"A prior timing attempt already exists: {FAILURE_REPORT}")
    if TIMING_ROOT.exists():
        allowed = {
            "authorization_snapshot.json",
            "environment.json",
            "input_audit.json",
            "resolved_timing_config.json",
        }
        existing = {path.relative_to(TIMING_ROOT).as_posix() for path in TIMING_ROOT.rglob("*") if path.is_file()}
        require(
            existing <= allowed and not (TIMING_ROOT / "training").exists(),
            f"Refusing to overwrite or repeat timing: {TIMING_ROOT}",
        )

    validated = validate_only(candidate)
    run = validated["run_config"]
    input_audit = validated["input_audit"]
    environment = validated["environment"]
    TIMING_ROOT.mkdir(parents=True, exist_ok=True)
    write_json(
        TIMING_ROOT / "authorization_snapshot.json",
        {
            "approved_by": candidate["timing_authorization"]["approved_by"],
            "approval_date": candidate["timing_authorization"]["approval_date"],
            "authorized_scope": candidate["timing_authorization"]["scope"],
            "epochs": 1,
            "seed": 17,
            "train": 2270,
            "validation": 972,
            "metrics_prohibited": True,
            "retry_authorized": False,
            "scientific_training_authorized": False,
            "other_seed_authorized": False,
            "other_candidate_authorized": False,
            "final_event_access_authorized": False,
        },
    )
    write_json(TIMING_ROOT / "input_audit.json", input_audit)
    write_json(TIMING_ROOT / "resolved_timing_config.json", run)
    write_json(TIMING_ROOT / "environment.json", environment)

    # Consume the one-shot permission immediately before model loading.
    update_authorization_state(config_path, candidate, "TIMING_ATTEMPT_IN_PROGRESS", False)
    training = yolo_baseline.run_training(run, TIMING_ROOT, input_audit)
    require(training["model_metrics_extracted"] is False, "Shared runner extracted prohibited metrics")
    epoch_seconds = read_epoch_seconds_without_model_metrics(Path(training["results_csv"]))
    projected_minutes = epoch_seconds * 30.0 / 60.0
    band = timing_band(projected_minutes, candidate)
    next_gate = (
        "HARD_STOP_DO_NOT_AUTHORIZE_P09_SCIENTIFIC_RUN"
        if band == "HARD_STOP_ABOVE_FOUR_HOURS"
        else "REQUEST_SEPARATE_AUTHORIZATION_FOR_30_EPOCH_SEED17_SCIENTIFIC_RUN"
    )
    result = {
        "status": "PASS",
        "candidate_id": VARIANT_ID,
        "transform_protocol_version": PROTOCOL_VERSION,
        "control": "Y8-UAV-B00",
        "purpose": "one temporary timing epoch only",
        "seed": 17,
        "train_samples": 2270,
        "validation_samples": 972,
        "complete_timing_epochs": 1,
        "measured_epoch_seconds_including_validation_and_checkpoint": epoch_seconds,
        "observed_one_epoch_total_wall_seconds": training["timing"]["total_wall_seconds"],
        "projected_30_epoch_minutes": projected_minutes,
        "time_band": band,
        "model_metrics_prohibited": True,
        "trainer_console_auto_emitted_metrics": True,
        "metrics_extracted_to_timing_report": False,
        "metrics_interpreted": False,
        "metrics_used_for_scientific_selection": False,
        "scientific_training_completed": False,
        "other_seed_run": False,
        "other_candidate_run": False,
        "static_report_sha256": candidate["no_training_result"]["report_sha256"],
        "loader_report_sha256": candidate["no_training_result"]["loader_report_sha256"],
        "checks": {
            "same_initial_weights": True,
            "same_seed_17": True,
            "same_full_population": input_audit["total"] == 3242,
            "same_train_validation_roles": input_audit["counts"] == {"TRAIN": 2270, "VALIDATION": 972},
            "one_epoch_only": training["epochs_completed"] == 1,
            "one_checkpoint_written": training["epoch_checkpoint_count"] == 1,
            "registered_p09_v2_profile_used": training["registered_augmentation_profile"]
            == candidate["profile"],
            "model_metrics_not_extracted": training["model_metrics_extracted"] is False,
            "metrics_not_used_for_selection": True,
            "zero_final_event_references": input_audit["final_event_audit"]["sealed_references"] == 0,
            "zero_final_event_source_reads": input_audit["source_data_reads_from_final_event"] == 0,
            "scientific_training_not_run": True,
            "other_seed_not_run": True,
            "other_candidate_not_run": True,
        },
        "next_gate": next_gate,
    }
    require(all(result["checks"].values()), "A P09 timing safety check failed")
    write_json(TIMING_ROOT / "result.json", {**result, "training_completion": training})
    write_json(SANITIZED_REPORT, result)
    candidate["timing_result"] = {
        "status": "PASS",
        "report": SANITIZED_REPORT.relative_to(ROOT).as_posix(),
        "measured_epoch_seconds": epoch_seconds,
        "projected_30_epoch_minutes": projected_minutes,
        "time_band": band,
        "metrics_extracted_or_interpreted": False,
        "next_gate": next_gate,
    }
    update_authorization_state(config_path, candidate, "TIMING_EPOCH_COMPLETE_WAITING_MIGUEL_TIME_REVIEW", True)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--stage", choices=("validate", "timing"), default="validate")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    candidate = load_candidate(args.config)
    if args.stage == "validate":
        validated = validate_only(candidate)
        logger.info(json.dumps({
            "status": "PASS",
            "candidate_id": VARIANT_ID,
            "transform_protocol_version": PROTOCOL_VERSION,
            "samples": validated["input_audit"]["total"],
            "train": validated["input_audit"]["counts"]["TRAIN"],
            "validation": validated["input_audit"]["counts"]["VALIDATION"],
            "seed": 17,
            "epochs_started": 0,
            "model_loaded": False,
            "metrics_prohibited": True,
            "scientific_training_authorized": False,
            "other_seed_authorized": False,
            "other_candidate_authorized": False,
            "laura_references": 0,
            "laura_source_reads": 0,
            "next_gate": "RUN_EXACTLY_ONE_AUTHORIZED_P09_ATTENUATED_TIMING_EPOCH",
        }, indent=2, sort_keys=True))
        return
    result = run_timing(args.config, candidate)
    logger.info("P09_ATTENUATED_TIMING_HANDOFF_BEGIN")
    logger.info(json.dumps({
        "status": result["status"],
        "candidate_id": VARIANT_ID,
        "complete_timing_epochs": 1,
        "measured_epoch_seconds": result["measured_epoch_seconds_including_validation_and_checkpoint"],
        "observed_total_wall_seconds": result["observed_one_epoch_total_wall_seconds"],
        "projected_30_epoch_minutes": result["projected_30_epoch_minutes"],
        "time_band": result["time_band"],
        "metrics_extracted_or_interpreted": False,
        "scientific_training_completed": False,
        "other_seed_run": False,
        "other_candidate_run": False,
        "laura_references": 0,
        "laura_source_reads": 0,
        "report": SANITIZED_REPORT.relative_to(ROOT).as_posix(),
        "report_sha256": sha256_file(SANITIZED_REPORT),
        "next_gate": result["next_gate"],
    }, indent=2, sort_keys=True))
    logger.info("P09_ATTENUATED_TIMING_HANDOFF_END")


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
            "metrics_extracted_or_interpreted": False,
            "instruction": "DO_NOT_RERUN_RETURN_THIS_BLOCK",
        }
        try:
            candidate = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
            if (
                candidate.get("timing_authorization_consumed") is True
                and candidate.get("timing_epoch_completed") is False
            ):
                write_json(FAILURE_REPORT, failure)
                update_authorization_state(
                    DEFAULT_CONFIG, candidate, "TIMING_ATTEMPT_FAILED_AUTHORIZATION_CONSUMED", False
                )
        except Exception:
            pass
        logger.error("P09_ATTENUATED_TIMING_FAILURE_HANDOFF_BEGIN")
        logger.error(json.dumps(failure, indent=2, sort_keys=True))
        logger.error("P09_ATTENUATED_TIMING_FAILURE_HANDOFF_END")
        raise
