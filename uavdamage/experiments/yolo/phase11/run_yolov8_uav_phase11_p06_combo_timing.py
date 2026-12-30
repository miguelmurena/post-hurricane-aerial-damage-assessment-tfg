#!/usr/bin/env python3
"""Run the separately authorized single timing epoch for Y8-UAV-COMBO-M125-R160.

One epoch, seed 17, metrics prohibited. The trainer console emits quality
numbers automatically; they are never extracted, stored or interpreted. The
only output that matters is how long one epoch took.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

from uavdamage._logging import get_logger
from uavdamage._paths import ROOT
from uavdamage.experiments.yolo import run_yolov8_uav_phase9_baseline as yolo_baseline
from uavdamage.experiments.yolo.phase11 import audit_yolov8_uav_phase11_p06_combo as combo_audit

logger = get_logger(__name__)

shared = yolo_baseline  # Historical module alias.


DEFAULT_CONFIG = ROOT / "configs/yolov8_uav_phase11_p06_combo_m125_r160.json"
CANDIDATE_ID = "Y8-UAV-COMBO-M125-R160"
TIMING_ROOT = ROOT / "outputs/local_context/yolov8_uav_phase11_p06_combo_m125_r160/timing/repeat_01"
SANITIZED_REPORT = ROOT / "reports/yolov8_uav/Y8-UAV-COMBO-M125-R160/timing_epoch.json"
RUN_ID = "Y8-UAV-COMBO-M125-R160__timing__seed17"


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
    require(config["candidate_id"] == CANDIDATE_ID, "Timing is restricted to the combo candidate")
    require(config["control"] == "Y8-UAV-R160", "The combo control changed")
    require(config["protocol_id"] == "Y8-UAV-PROTOCOL-v1", "Protocol changed")
    require(
        config["status"] == "NO_TRAINING_AUDIT_PASSED_TIMING_EPOCH_AUTHORIZED_NOT_STARTED",
        "The combo is not at the timing-epoch gate",
    )
    require(config["timing_epoch_authorized"] is True, "The timing epoch is not authorized")
    require(config["timing_epoch_completed"] is False, "The timing epoch is already complete")
    require(config["timing_authorization_consumed"] is False, "The timing authorization was consumed")
    require(config["timing_seed"] == 17, "The authorized timing seed is 17")
    require(config["allowed_timing_epochs"] == 1, "The timing limit changed")
    require(config["scientific_training_authorized"] is False, "Scientific training entered timing")
    require(config["candidate_metrics_may_be_viewed"] is False, "Timing metrics may not be viewed")
    require(
        config["no_training_result"]["status"]
        == "PASS_NO_TRAINING_GATES_NEEDS_TIMING_EPOCH_AUTHORIZATION",
        "The no-training gate has not passed",
    )
    require(config["dataset"]["materialized"] is True, "The combo dataset is not materialized")

    static_report = project_path(config["audit"]["sanitized_report"])
    loader_report = project_path(config["audit"]["sanitized_loader_report"])
    require(static_report.is_file() and loader_report.is_file(), "No-training evidence is missing")
    require(
        sha256_file(static_report) == config["no_training_result"]["report_sha256"],
        "The static audit report changed",
    )
    require(
        sha256_file(loader_report) == config["no_training_result"]["loader_report_sha256"],
        "The loader audit report changed",
    )
    loader_payload = json.loads(loader_report.read_text(encoding="utf-8"))
    require(
        loader_payload.get("status") == "PASS"
        and loader_payload.get("static_audit_sha256")
        == config["no_training_result"]["report_sha256"],
        "The loader gate is not valid",
    )
    return config


def build_timing_config(config: dict[str, Any]) -> dict[str, Any]:
    run = combo_audit.build_training_config(config, seed=17, epochs=1)
    run.update(
        {
            "run_id": RUN_ID,
            "status": "TIMING_ONLY",
            "output_root": str(TIMING_ROOT),
            "sanitized_report_root": str(SANITIZED_REPORT.parent),
            "phase11_candidate": {
                "purpose": "TIMING_ONLY",
                "control": "Y8-UAV-R160",
                "candidate_type": "DATASET_LEVEL_COMBINED_MARGIN_AND_RESOLUTION",
                "metrics_used_for_scientific_selection": False,
                "model_metrics_prohibited": True,
                "scientific_training_authorized": False,
                "next_candidate_preparation_authorized": False,
            },
        }
    )
    run["training"]["run_name"] = RUN_ID
    combo_audit.validate_training_config(config, run, seed=17, epochs=1)
    require(run["training"]["epochs"] == 1, "Timing must run exactly one epoch")
    return run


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


def validate_only(config: dict[str, Any]) -> dict[str, Any]:
    run = build_timing_config(config)
    rows, input_audit = yolo_baseline.validate_inputs(run)
    environment = yolo_baseline.environment_record(run)
    yolo_baseline.validate_environment(run, environment)
    require(len(rows) == 3242, "The full combo population was not selected")
    require(input_audit["counts"] == {"TRAIN": 2270, "VALIDATION": 972}, "Split changed")
    require(input_audit["final_event_audit"]["sealed_references"] == 0, "Final event entered timing")
    require(input_audit["source_data_reads_from_final_event"] == 0, "Final event was read")
    return {"run_config": run, "input_audit": input_audit, "environment": environment}


def run_timing(config_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    require(
        not SANITIZED_REPORT.exists(),
        f"Refusing to overwrite or repeat the timing report: {SANITIZED_REPORT}",
    )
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
            "do_not_combine_lift_scope": config["authorization"][
                "do_not_combine_with_margin_10_lift_scope"
            ],
            "static_report_sha256": config["no_training_result"]["report_sha256"],
            "loader_report_sha256": config["no_training_result"]["loader_report_sha256"],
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
        "candidate_id": CANDIDATE_ID,
        "control": "Y8-UAV-R160",
        "purpose": "one-epoch timing only",
        "seed": 17,
        "input_size": 160,
        "context_margin_fraction": 0.125,
        "complete_timing_epochs": 1,
        "measured_epoch_seconds_including_validation_and_checkpoint": epoch_seconds,
        "observed_one_epoch_total_wall_seconds": training["timing"]["total_wall_seconds"],
        "projected_30_epoch_minutes": projected_minutes,
        "projected_two_seed_total_minutes": projected_minutes * 2.0,
        "time_band": timing_band(projected_minutes, config),
        "control_reference_minutes_per_run": 120.1667,
        "metrics_used_for_scientific_selection": False,
        "model_metrics_prohibited": True,
        "trainer_console_auto_emitted_metrics": True,
        "metrics_extracted_to_timing_report": False,
        "metrics_interpreted": False,
        "scientific_training_completed": False,
        "next_candidate_prepared": False,
        "static_report_sha256": config["no_training_result"]["report_sha256"],
        "loader_report_sha256": config["no_training_result"]["loader_report_sha256"],
        "training_completion": training,
        "checks": {
            "same_initial_weights": True,
            "same_seed_17": True,
            "same_full_population": input_audit["total"] == 3242,
            "same_train_validation_roles": input_audit["counts"]
            == {"TRAIN": 2270, "VALIDATION": 972},
            "one_epoch_only": training["epochs_completed"] == 1,
            "one_checkpoint_written": training["epoch_checkpoint_count"] == 1,
            "zero_augmentation": training["zero_augmentation"],
            "metrics_not_used_for_selection": True,
            "zero_final_event_references": input_audit["final_event_audit"]["sealed_references"] == 0,
            "zero_final_event_source_reads": input_audit["source_data_reads_from_final_event"] == 0,
            "scientific_training_not_run": True,
            "next_candidate_not_prepared": True,
        },
        "next_gate": "REQUEST_SEPARATE_AUTHORIZATION_FOR_THE_30_EPOCH_SEED_17_AND_29_SCIENTIFIC_RUNS",
    }
    require(all(full_result["checks"].values()), "A combo timing safety check failed")

    yolo_baseline.write_json(TIMING_ROOT / "result.json", full_result)
    sanitized = {key: value for key, value in full_result.items() if key != "training_completion"}
    yolo_baseline.write_json(SANITIZED_REPORT, sanitized)

    config["timing_epoch_completed"] = True
    config["timing_authorization_consumed"] = True
    config["status"] = "TIMING_EPOCH_COMPLETE_WAITING_MIGUEL_TIME_APPROVAL"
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
                    "samples": validated["input_audit"]["total"],
                    "input_size": 160,
                    "context_margin_fraction": 0.125,
                    "epochs_started": 0,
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
        "complete_timing_epochs": result["complete_timing_epochs"],
        "measured_epoch_seconds": result[
            "measured_epoch_seconds_including_validation_and_checkpoint"
        ],
        "observed_total_wall_seconds": result["observed_one_epoch_total_wall_seconds"],
        "projected_30_epoch_minutes": result["projected_30_epoch_minutes"],
        "projected_two_seed_total_minutes": result["projected_two_seed_total_minutes"],
        "time_band": result["time_band"],
        "control_reference_minutes_per_run": result["control_reference_minutes_per_run"],
        "one_epoch_only": result["checks"]["one_epoch_only"],
        "same_full_population": result["checks"]["same_full_population"],
        "metrics_extracted_or_interpreted": False,
        "scientific_training_completed": False,
        "laura_references": 0,
        "laura_source_reads": 0,
        "report": SANITIZED_REPORT.relative_to(ROOT).as_posix(),
        "report_sha256": sha256_file(SANITIZED_REPORT),
        "next_gate": result["next_gate"],
    }
    logger.info("COMBO_TIMING_HANDOFF_BEGIN")
    logger.info(json.dumps(handoff, indent=2, sort_keys=True))
    logger.info("COMBO_TIMING_HANDOFF_END")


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
        logger.error("COMBO_TIMING_FAILURE_HANDOFF_BEGIN")
        logger.error(json.dumps(failure, indent=2, sort_keys=True))
        logger.error("COMBO_TIMING_FAILURE_HANDOFF_END")
        raise
