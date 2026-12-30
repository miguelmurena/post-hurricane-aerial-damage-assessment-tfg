#!/usr/bin/env python3
"""Run the separately authorized single timing epoch for UAV-P04 only."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

from PIL import __version__ as PILLOW_VERSION

from uavdamage._logging import get_logger
from uavdamage._paths import ROOT
from uavdamage.experiments.yolo import run_yolov8_uav_phase9_baseline as yolo_baseline
from uavdamage.experiments.yolo.phase11.yolov8_uav_phase11_p04_mask import (
    PROTOCOL_VERSION,
    VARIANT_ID,
    validate_profile,
)

logger = get_logger(__name__)

shared = yolo_baseline  # Historical module alias.


DEFAULT_CONFIG = ROOT / "configs/yolov8_uav_phase11_p04_mask.json"
BASELINE_CONFIG = ROOT / "configs/yolov8_uav_phase9_baseline.json"
STATE_PATH = ROOT / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json"
TIMING_ROOT = ROOT / "outputs/local_context/yolov8_uav_phase11_p04_mask/timing/repeat_01"
SANITIZED_REPORT = ROOT / "reports/yolov8_uav/Y8-UAV-P04-MASK/timing_epoch.json"
RUN_ID = "Y8-UAV-P04-MASK__timing__seed17"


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


def load_candidate(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    require(config["candidate_id"] == VARIANT_ID, "Timing is restricted to P04")
    require(config["control"] == "Y8-UAV-B00", "P04 control changed")
    require(config["protocol_id"] == "Y8-UAV-PROTOCOL-v1", "Protocol changed")
    require(
        config["transform_protocol_version"] == PROTOCOL_VERSION,
        "P04 v2 transform protocol changed",
    )
    require(config["status"] == "TIMING_EPOCH_AUTHORIZED_NOT_STARTED", "P04 timing status changed")
    require(config["timing_epoch_authorized"] is True, "Timing epoch is not authorized")
    require(config["timing_epoch_completed"] is False, "Timing epoch is already complete")
    require(config["timing_authorization_consumed"] is False, "Timing authorization was consumed")
    require(config["scientific_training_authorized"] is False, "Scientific training entered timing")
    require(config["candidate_metrics_may_be_viewed"] is False, "Timing metrics may not be viewed")
    require(
        config["next_candidate_preparation_authorized"] is False,
        "A later candidate entered P04 timing",
    )
    require(
        config["no_training_result"]["status"] == "PASS_NO_TRAINING_GATES_NEEDS_TIMING_EPOCH_AUTHORIZATION",
        "P04 no-training gate changed",
    )
    require(
        config["no_training_result"]["transform_protocol_version"] == PROTOCOL_VERSION,
        "P04 no-training evidence is not v2",
    )
    require(
        PILLOW_VERSION == config["environment"]["required_pillow_version"],
        "P04 Pillow rasterizer changed",
    )
    require(state["current_candidate"]["logical_id"] == VARIANT_ID, "P04 is not current")
    require(
        state["status"] == "P04_MASK_V2_TIMING_AUTHORIZED_NOT_STARTED",
        "P04 timing state changed",
    )
    require(
        state["current_candidate"]["transform_protocol_version"] == PROTOCOL_VERSION,
        "State does not select P04 v2",
    )
    require(
        state["current_candidate"]["no_training_gate"] == "PASS_V2_STATIC_AND_REAL_LOADER",
        "State does not record both P04 v2 no-training passes",
    )
    require(state["current_candidate"]["timing_epoch_authorized"] is True, "State does not authorize timing")
    require(state["current_candidate"]["timing_epoch_completed"] is False, "State says timing is complete")
    require(
        state["current_candidate"]["timing_authorization_consumed"] is False,
        "State says timing authorization was consumed",
    )
    require(
        state["current_candidate"]["allowed_timing_epochs"] == 1
        and state["current_candidate"]["allowed_timing_seed"] == 17,
        "State timing limit changed",
    )
    require(
        state["current_candidate"]["timing_metrics_prohibited"] is True,
        "State unlocked timing metrics",
    )
    require(
        state["current_candidate"]["scientific_training_authorized"] is False,
        "State authorizes scientific training",
    )
    require(state["next_candidate_locked_until_current_closure"] is True, "Next candidate is unlocked")
    validate_profile(config["profile"])
    report = project_path(config["audit"]["sanitized_report"])
    loader_report = project_path(config["audit"]["sanitized_loader_report"])
    require(report.is_file() and loader_report.is_file(), "P04 no-training evidence is missing")
    require(
        sha256_file(report) == config["no_training_result"]["report_sha256"],
        "P04 no-training report changed",
    )
    require(
        sha256_file(loader_report) == config["no_training_result"]["loader_report_sha256"],
        "P04 loader report changed",
    )
    static_payload = json.loads(report.read_text(encoding="utf-8"))
    loader_payload = json.loads(loader_report.read_text(encoding="utf-8"))
    require(
        static_payload.get("transform_protocol_version") == PROTOCOL_VERSION
        and static_payload.get("status") == "PASS_NO_TRAINING_GATES_NEEDS_TIMING_EPOCH_AUTHORIZATION",
        "P04 static v2 gate is not valid",
    )
    require(
        loader_payload.get("transform_protocol_version") == PROTOCOL_VERSION
        and loader_payload.get("status") == "PASS"
        and loader_payload.get("static_audit_sha256") == config["no_training_result"]["report_sha256"],
        "P04 loader v2 gate is not valid",
    )
    return config


def build_timing_config(candidate: dict[str, Any]) -> dict[str, Any]:
    baseline = yolo_baseline.load_config(BASELINE_CONFIG)
    run = copy.deepcopy(baseline)
    run.pop("completion", None)
    run.update(
        {
            "experiment_id": VARIANT_ID,
            "run_id": RUN_ID,
            "phase": 11,
            "status": "TIMING_ONLY",
            "dataset_id": baseline["dataset_id"],
            "dataset_summary": candidate["dataset"]["dataset_summary"],
            "materialized_manifest": candidate["dataset"]["materialized_manifest"],
            "dataset_yaml": candidate["dataset"]["dataset_yaml"],
            "expected_dataset_sha256": candidate["dataset"]["expected_dataset_sha256"],
            "expected_effective_assignment_sha256": candidate["dataset"][
                "expected_effective_assignment_sha256"
            ],
            "expected_materialized_manifest_sha256": candidate["dataset"][
                "expected_materialized_manifest_sha256"
            ],
            "expected_counts": {
                "train": candidate["dataset"]["expected_counts"]["TRAIN"],
                "validation": candidate["dataset"]["expected_counts"]["VALIDATION"],
                "total": candidate["dataset"]["expected_counts"]["total"],
                "sources": candidate["dataset"]["expected_counts"]["sources"],
                "validation_source_class_cells": candidate["dataset"]["expected_counts"][
                    "validation_source_class_cells"
                ],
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
                "next_candidate_preparation_authorized": False,
            },
        }
    )
    run["training"]["epochs"] = 1
    run["training"]["run_name"] = RUN_ID
    validate_timing_config(candidate, baseline, run)
    return run


def validate_timing_config(
    candidate: dict[str, Any], baseline: dict[str, Any], run: dict[str, Any]
) -> None:
    require(run["experiment_id"] == VARIANT_ID, "Unexpected timing candidate")
    require(run["phase"] == 11 and run["status"] == "TIMING_ONLY", "Timing scope changed")
    for key in ("weights", "environment", "evaluation", "final_event_seal"):
        require(run[key] == baseline[key], f"B00 control changed: {key}")
    require(run["expected_counts"] == baseline["expected_counts"], "Population changed")
    require(run["training"]["epochs"] == 1, "Timing must run exactly one epoch")
    require(run["training"]["imgsz"] == 96, "B00 input size changed")
    require(run["training"]["batch"] == 16, "B00 batch changed")
    require(run["training"]["seed"] == 17, "B00 seed changed")
    require(run["training"]["workers"] == 0, "Worker policy changed")
    require(run["training"]["amp"] is False, "AMP changed")
    require(run["training"]["deterministic"] is True, "Determinism changed")
    require(run["training"]["patience"] == 0, "Early stopping entered timing")
    require(run["training"]["save_period"] == 1, "Checkpoint policy changed")
    require(
        all(float(value) == 0.0 for value in run["training"]["augmentation"].values()),
        "Unregistered augmentation entered timing",
    )
    require(run["phase11_augmentation"] == candidate["profile"], "P04 profile changed")
    require(
        run["phase11_candidate"]["transform_protocol_version"]
        == PROTOCOL_VERSION,
        "Timing did not freeze P04 v2",
    )
    require(
        yolo_baseline.augmentation_profile(run) == candidate["profile"],
        "Shared trainer did not register the exact P04 v2 profile",
    )
    require(run["phase11_candidate"]["model_metrics_prohibited"] is True, "Timing metrics unlocked")
    require(run["phase11_candidate"]["scientific_training_authorized"] is False, "Scientific training unlocked")


def timing_band(projected_minutes: float, candidate: dict[str, Any]) -> str:
    policy = candidate["cost"]
    target = float(policy["target_minutes"])
    upper = float(policy["hard_stop_above_minutes"])
    if projected_minutes < target:
        return "WITHIN_TARGET"
    if projected_minutes <= upper:
        return "REQUIRES_SEPARATE_SCIENTIFIC_RUN_AUTHORIZATION"
    return "HARD_STOP_ABOVE_FOUR_HOURS"


def read_epoch_seconds(path: Path) -> float:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    require(len(rows) == 1, "Timing results must contain exactly one epoch")
    normalized = {key.strip(): value for key, value in rows[0].items()}
    require("time" in normalized, "Timing result has no time column")
    return float(normalized["time"])


def validate_only(candidate: dict[str, Any]) -> dict[str, Any]:
    run = build_timing_config(candidate)
    rows, input_audit = yolo_baseline.validate_inputs(run)
    environment = yolo_baseline.environment_record(run)
    yolo_baseline.validate_environment(run, environment)
    require(len(rows) == 3242, "Full P04 population was not selected")
    require(input_audit["counts"] == {"TRAIN": 2270, "VALIDATION": 972}, "Split changed")
    require(input_audit["final_event_audit"]["sealed_references"] == 0, "Final event entered timing")
    require(input_audit["source_data_reads_from_final_event"] == 0, "Final event was read")
    return {"run_config": run, "input_audit": input_audit, "environment": environment}


def run_timing(candidate: dict[str, Any]) -> dict[str, Any]:
    require(
        not SANITIZED_REPORT.exists(),
        f"Refusing to overwrite or repeat timing report: {SANITIZED_REPORT}",
    )
    if TIMING_ROOT.exists():
        allowed_preflight_files = {
            "authorization_snapshot.json",
            "environment.json",
            "input_audit.json",
            "resolved_timing_config.json",
        }
        existing_files = {
            path.relative_to(TIMING_ROOT).as_posix()
            for path in TIMING_ROOT.rglob("*")
            if path.is_file()
        }
        require(
            existing_files <= allowed_preflight_files
            and not (TIMING_ROOT / "training").exists()
            and not (TIMING_ROOT / "result.json").exists(),
            f"Refusing to overwrite or repeat timing: {TIMING_ROOT}",
        )
    validated = validate_only(candidate)
    run = validated["run_config"]
    input_audit = validated["input_audit"]
    environment = validated["environment"]
    TIMING_ROOT.mkdir(parents=True, exist_ok=True)
    yolo_baseline.write_json(
        TIMING_ROOT / "authorization_snapshot.json",
        {
            "approved_by": candidate["timing_authorization"]["approved_by"],
            "approval_date": candidate["timing_authorization"]["approval_date"],
            "authorized_scope": candidate["timing_authorization"]["scope"],
            "transform_protocol_version": PROTOCOL_VERSION,
            "static_report_sha256": candidate["no_training_result"]["report_sha256"],
            "loader_report_sha256": candidate["no_training_result"]["loader_report_sha256"],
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
    full_result = {
        "status": "PASS",
        "candidate_id": VARIANT_ID,
        "transform_protocol_version": PROTOCOL_VERSION,
        "control": "Y8-UAV-B00",
        "purpose": "one-epoch timing only",
        "seed": 17,
        "complete_timing_epochs": 1,
        "measured_epoch_seconds_including_validation_and_checkpoint": epoch_seconds,
        "observed_one_epoch_total_wall_seconds": training["timing"]["total_wall_seconds"],
        "projected_30_epoch_minutes": projected_minutes,
        "time_band": timing_band(projected_minutes, candidate),
        "metrics_used_for_scientific_selection": False,
        "model_metrics_prohibited": True,
        "trainer_console_auto_emitted_metrics": True,
        "metrics_extracted_to_timing_report": False,
        "metrics_interpreted": False,
        "scientific_training_completed": False,
        "next_candidate_prepared": False,
        "static_report_sha256": candidate["no_training_result"]["report_sha256"],
        "loader_report_sha256": candidate["no_training_result"]["loader_report_sha256"],
        "training_completion": training,
        "checks": {
            "same_initial_weights": True,
            "same_seed_17": True,
            "same_full_population": input_audit["total"] == 3242,
            "same_train_validation_roles": input_audit["counts"] == {"TRAIN": 2270, "VALIDATION": 972},
            "one_epoch_only": training["epochs_completed"] == 1,
            "one_checkpoint_written": training["epoch_checkpoint_count"] == 1,
            "registered_p04_profile_used": training["registered_augmentation_profile"] == candidate["profile"],
            "metrics_not_used_for_selection": True,
            "zero_final_event_references": input_audit["final_event_audit"]["sealed_references"] == 0,
            "zero_final_event_source_reads": input_audit["source_data_reads_from_final_event"] == 0,
            "scientific_training_not_run": True,
            "next_candidate_not_prepared": True,
        },
        "next_gate": "REQUEST_SEPARATE_AUTHORIZATION_FOR_30_EPOCH_SEED17_SCIENTIFIC_RUN",
    }
    require(all(full_result["checks"].values()), "A P04 timing safety check failed")
    yolo_baseline.write_json(TIMING_ROOT / "result.json", full_result)
    sanitized = {key: value for key, value in full_result.items() if key != "training_completion"}
    yolo_baseline.write_json(SANITIZED_REPORT, sanitized)
    return sanitized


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
        result = {
            "status": "PASS",
            "candidate_id": VARIANT_ID,
            "samples": validated["input_audit"]["total"],
            "epochs_started": 0,
            "next_gate": "RUN_EXACTLY_ONE_AUTHORIZED_TIMING_EPOCH",
        }
        logger.info(json.dumps(result, indent=2, sort_keys=True))
        return
    result = run_timing(candidate)
    handoff = {
        "status": result["status"],
        "candidate_id": VARIANT_ID,
        "transform_protocol_version": PROTOCOL_VERSION,
        "complete_timing_epochs": result["complete_timing_epochs"],
        "measured_epoch_seconds": result["measured_epoch_seconds_including_validation_and_checkpoint"],
        "observed_total_wall_seconds": result["observed_one_epoch_total_wall_seconds"],
        "projected_30_epoch_minutes": result["projected_30_epoch_minutes"],
        "time_band": result["time_band"],
        "same_full_population": result["checks"]["same_full_population"],
        "same_train_validation_roles": result["checks"]["same_train_validation_roles"],
        "one_epoch_only": result["checks"]["one_epoch_only"],
        "one_checkpoint_written": result["checks"]["one_checkpoint_written"],
        "registered_p04_profile_used": result["checks"]["registered_p04_profile_used"],
        "metrics_used_for_scientific_selection": False,
        "metrics_extracted_or_interpreted": False,
        "scientific_training_completed": False,
        "next_candidate_prepared": False,
        "laura_references": 0,
        "laura_source_reads": 0,
        "report": SANITIZED_REPORT.relative_to(ROOT).as_posix(),
        "report_sha256": sha256_file(SANITIZED_REPORT),
        "next_gate": result["next_gate"],
    }
    logger.info("P04_TIMING_HANDOFF_BEGIN")
    logger.info(json.dumps(handoff, indent=2, sort_keys=True))
    logger.info("P04_TIMING_HANDOFF_END")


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
        logger.error("P04_TIMING_FAILURE_HANDOFF_BEGIN")
        logger.error(json.dumps(failure, indent=2, sort_keys=True))
        logger.error("P04_TIMING_FAILURE_HANDOFF_END")
        raise
