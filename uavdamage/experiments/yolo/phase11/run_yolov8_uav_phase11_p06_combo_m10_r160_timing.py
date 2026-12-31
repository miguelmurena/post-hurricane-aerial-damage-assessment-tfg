#!/usr/bin/env python3
"""Run the one authorized timing epoch for Y8-UAV-COMBO-M10-R160."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

from uavdamage._logging import get_logger
from uavdamage._paths import ROOT
from uavdamage.experiments.yolo.phase11 import audit_yolov8_uav_phase11_p06_combo_m10_r160 as audit
from uavdamage.experiments.yolo import run_yolov8_uav_phase9_baseline as yolo_baseline

logger = get_logger(__name__)

shared = yolo_baseline  # Historical module alias.


DEFAULT_CONFIG = ROOT / "configs/yolov8_uav_phase11_p06_combo_m10_r160.json"
CANDIDATE_ID = "Y8-UAV-COMBO-M10-R160"
TIMING_ROOT = ROOT / "outputs/local_context/yolov8_uav_phase11_p06_combo_m10_r160/timing/repeat_01"
SANITIZED_REPORT = ROOT / "reports/yolov8_uav/Y8-UAV-COMBO-M10-R160/timing_epoch.json"
RUN_ID = f"{CANDIDATE_ID}__timing__seed17"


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
    require(config["candidate_id"] == CANDIDATE_ID, "Timing is restricted to M10-R160")
    require(
        config["status"] == "NO_TRAINING_AUDIT_PASSED_TIMING_EPOCH_AUTHORIZED_NOT_STARTED",
        "Candidate is not at the timing gate",
    )
    require(config["timing_epoch_authorized"] is True, "Timing epoch is not authorized")
    require(config["timing_epoch_completed"] is False, "Timing already completed")
    require(config["timing_authorization_consumed"] is False, "Timing authorization consumed")
    require(config["timing_seed"] == 17 and config["allowed_timing_epochs"] == 1, "Timing limits changed")
    require(config["scientific_training_authorized"] is False, "Scientific training entered timing")
    require(config["candidate_metrics_may_be_viewed"] is False, "Timing metrics may not be viewed")
    for key, report_key in (
        ("sanitized_report", "report_sha256"),
        ("sanitized_loader_report", "loader_report_sha256"),
    ):
        path_value = project_path(config["audit"][key])
        require(path_value.is_file(), f"Audit report missing: {path_value}")
        require(
            sha256_file(path_value) == config["no_training_result"][report_key],
            f"Audit report changed: {path_value}",
        )
    return config


def build_timing_config(config: dict[str, Any]) -> dict[str, Any]:
    run = audit.build_training_config(config, seed=17, epochs=1)
    run.update(
        {
            "run_id": RUN_ID,
            "status": "TIMING_ONLY",
            "output_root": str(TIMING_ROOT),
            "sanitized_report_root": str(SANITIZED_REPORT.parent),
            "phase11_candidate": {
                "purpose": "TIMING_ONLY",
                "control": "Y8-UAV-R160",
                "model_metrics_prohibited": True,
                "scientific_training_authorized": False,
            },
        }
    )
    run["training"]["run_name"] = RUN_ID
    audit.validate_training_config(config, run, seed=17, epochs=1)
    return run


def validate_only(config: dict[str, Any]) -> dict[str, Any]:
    run = build_timing_config(config)
    rows, input_audit = yolo_baseline.validate_inputs(run)
    environment = yolo_baseline.environment_record(run)
    yolo_baseline.validate_environment(run, environment)
    require(len(rows) == 3242, "Full population not selected")
    require(input_audit["counts"] == {"TRAIN": 2270, "VALIDATION": 972}, "Split changed")
    require(input_audit["final_event_audit"]["sealed_references"] == 0, "Final event entered")
    require(input_audit["source_data_reads_from_final_event"] == 0, "Final event was read")
    return {"run_config": run, "input_audit": input_audit, "environment": environment}


def read_epoch_seconds(path: Path) -> float:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    require(len(rows) == 1, "Timing results must contain exactly one epoch")
    row = {key.strip(): value for key, value in rows[0].items()}
    require("time" in row, "Timing results have no time column")
    return float(row["time"])


def timing_band(projected: float, config: dict[str, Any]) -> str:
    if projected < float(config["cost"]["target_minutes"]):
        return "WITHIN_TARGET"
    if projected <= float(config["cost"]["hard_stop_above_minutes"]):
        return "CONDITIONALLY_AUTHORIZED"
    return "HARD_STOP_ABOVE_240_MINUTES"


def run_timing(config_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    require(not SANITIZED_REPORT.exists(), "Refusing to repeat or overwrite timing")
    require(not (TIMING_ROOT / "training").exists(), "Timing training directory already exists")
    validated = validate_only(config)
    run = validated["run_config"]
    input_audit = validated["input_audit"]
    environment = validated["environment"]
    TIMING_ROOT.mkdir(parents=True, exist_ok=True)
    yolo_baseline.write_json(TIMING_ROOT / "resolved_timing_config.json", run)
    yolo_baseline.write_json(TIMING_ROOT / "input_audit.json", input_audit)
    yolo_baseline.write_json(TIMING_ROOT / "environment.json", environment)
    yolo_baseline.write_json(TIMING_ROOT / "authorization_snapshot.json", config["authorization"])

    training = yolo_baseline.run_training(run, TIMING_ROOT, input_audit)
    epoch_seconds = read_epoch_seconds(Path(training["results_csv"]))
    projected = epoch_seconds * 30.0 / 60.0
    result = {
        "status": "PASS",
        "candidate_id": CANDIDATE_ID,
        "purpose": "one-epoch timing only",
        "seed": 17,
        "input_size": 160,
        "context_margin_fraction": 0.1,
        "complete_timing_epochs": 1,
        "measured_epoch_seconds_including_validation_and_checkpoint": epoch_seconds,
        "observed_one_epoch_total_wall_seconds": training["timing"]["total_wall_seconds"],
        "projected_30_epoch_minutes": projected,
        "projected_three_seed_total_minutes": projected * 3.0,
        "time_band": timing_band(projected, config),
        "metrics_used_for_scientific_selection": False,
        "model_metrics_prohibited": True,
        "metrics_extracted_to_timing_report": False,
        "metrics_interpreted": False,
        "checks": {
            "same_initial_weights": True,
            "same_seed_17": True,
            "same_full_population": input_audit["total"] == 3242,
            "same_train_validation_roles": input_audit["counts"] == {"TRAIN": 2270, "VALIDATION": 972},
            "one_epoch_only": training["epochs_completed"] == 1,
            "one_checkpoint_written": training["epoch_checkpoint_count"] == 1,
            "zero_augmentation": training["zero_augmentation"],
            "zero_final_event_references": input_audit["final_event_audit"]["sealed_references"] == 0,
            "zero_final_event_source_reads": input_audit["source_data_reads_from_final_event"] == 0,
            "scientific_training_not_run": True,
        },
        "next_gate": (
            "RUN_APPROVE_THEN_SEEDS_17_29_43"
            if projected <= float(config["cost"]["hard_stop_above_minutes"])
            else "STOP_AND_RETURN_THIS_REPORT"
        ),
    }
    require(all(result["checks"].values()), "A timing safety check failed")
    yolo_baseline.write_json(TIMING_ROOT / "result.json", {**result, "training_completion": training})
    yolo_baseline.write_json(SANITIZED_REPORT, result)
    config["timing_epoch_completed"] = True
    config["timing_authorization_consumed"] = True
    config["status"] = "TIMING_EPOCH_COMPLETE_CONDITIONAL_AUTHORIZATION_PENDING_REGISTRATION"
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return result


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
                    "epochs_started": 0,
                    "next_gate": "RUN_ONE_TIMING_EPOCH",
                },
                indent=2,
            )
        )
        return
    result = run_timing(args.config, config)
    logger.info("M10_R160_TIMING_HANDOFF_BEGIN")
    logger.info(json.dumps(result, indent=2, sort_keys=True))
    logger.info("M10_R160_TIMING_HANDOFF_END")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        logger.error("M10_R160_TIMING_FAILURE_HANDOFF_BEGIN")
        logger.error(
            json.dumps(
                {
                    "status": "FAIL",
                    "candidate_id": CANDIDATE_ID,
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                    "rerun_authorized": False,
                    "instruction": "DO_NOT_RERUN_RETURN_THIS_BLOCK",
                },
                indent=2,
            )
        )
        logger.error("M10_R160_TIMING_FAILURE_HANDOFF_END")
        raise
