#!/usr/bin/env python3
"""Run exactly one authorized 30-epoch B00 seed-71 scientific control."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

from uavdamage._logging import get_logger
from uavdamage._paths import ROOT
from uavdamage.experiments.yolo.confirmation.seed_confirmation import (
    Confirmation, active_branch, project_path, read_json, require, sha256_file, write_json,
)

from uavdamage.experiments.yolo import run_yolov8_uav_phase9_baseline as yolo_baseline
from uavdamage.experiments.yolo.prepare_yolov8_uav_r160_flips_five_seed_confirmation import (
    build_run_config as build_prepared_run,
    load_preparation_config,
    validate_frozen_evidence,
)

logger = get_logger(__name__)

shared = yolo_baseline  # Historical module alias.


DEFAULT_CONFIG = ROOT / "configs/yolov8_uav_b00_seed71_scientific.json"
STATE_PATH = ROOT / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json"
CONDITION = "Y8-UAV-B00"
SEED = 71
EPOCHS = 30
RUN_ID = "Y8-UAV-B00__baseline_no_augmentation__seed71"
AUTHORIZED = "B00_SEED71_SCIENTIFIC_AUTHORIZED_NOT_STARTED"
IN_PROGRESS = "B00_SEED71_SCIENTIFIC_IN_PROGRESS_AUTHORIZATION_CONSUMED"
COMPLETE = "B00_SEED71_SCIENTIFIC_COMPLETE_WAITING_MIGUEL_REVIEW"
FAILED = "B00_SEED71_SCIENTIFIC_FAILED_AUTHORIZATION_CONSUMED"

CONFIRMATION = Confirmation(
    "b00", CONDITION, SEED, RUN_ID, AUTHORIZED, IN_PROGRESS, COMPLETE, FAILED,
)
artifact_paths = CONFIRMATION.artifact_paths


def validate_completed_seed59_sequence(config: Mapping[str, Any]) -> None:
    expected_statuses = {
        "configs/yolov8_uav_b00_seed59_scientific.json": "B00_SEED59_SCIENTIFIC_COMPLETE_WAITING_MIGUEL_REVIEW",
        "configs/yolov8_uav_r160_seed59_scientific.json": "R160_SEED59_SCIENTIFIC_COMPLETE_WAITING_MIGUEL_REVIEW",
        "configs/yolov8_uav_flips_seed59_scientific.json": "FLIPS_SEED59_SCIENTIFIC_COMPLETE_WAITING_MIGUEL_REVIEW",
    }
    for artifact in config["required_completed_seed59_artifacts"]:
        path = project_path(artifact["path"])
        require(path.is_file(), f"Required completed seed-59 artifact is missing: {artifact['path']}")
        require(
            sha256_file(path) == artifact["sha256"],
            f"Required completed seed-59 artifact changed: {artifact['path']}",
        )
        if artifact["path"] in expected_statuses:
            prior = read_json(path)
            require(prior["status"] == expected_statuses[artifact["path"]], "A seed-59 authorization is not closed")
            require(prior["authorization_consumed"] is True, "A seed-59 authorization was not consumed")
            require(prior["scientific_training_completed"] is True, "A seed-59 run is incomplete")
            require(prior["scientific_training_authorized"] is False, "A seed-59 run remains executable")


def validate_existing_artifacts(config: Mapping[str, Any]) -> None:
    output_root, report_root, failure_report, handoff_report = artifact_paths(config)
    require(not output_root.exists(), "B00 seed-71 output already exists; retry is not authorized")
    require(not report_root.exists(), "B00 seed-71 report already exists; retry is not authorized")
    require(not failure_report.exists(), "A prior B00 seed-71 attempt already failed")
    require(not handoff_report.exists(), "B00 seed-71 handoff already exists")


def load_authorization(
    path: Path = DEFAULT_CONFIG,
) -> tuple[dict[str, Any], dict[str, Any]]:
    config = read_json(path)
    require(active_branch() == "miguel/uav-preprocessing", "Wrong active Git branch")
    require(
        config["authorization_id"] == "Y8-UAV-B00-SEED71-SCIENTIFIC-AUTH-v1",
        "B00 authorization ID changed",
    )
    require(config["authorization_date"] == "2026-08-31", "Authorization date changed")
    require(config["authorized_by"] == "Miguel", "Scientific approver changed")
    require(config["status"] == AUTHORIZED, "B00 seed-71 scientific status changed")
    require(config["scientific_training_authorized"] is True, "B00 science is not authorized")
    require(config["scientific_metrics_authorized"] is True, "Scientific metrics are locked")
    require(config["authorization_consumed"] is False, "B00 authorization was consumed")
    require(config["scientific_training_completed"] is False, "B00 science is already complete")
    require(config["model_loading_authorized"] is True, "Model loading is not authorized")
    require(config["condition"] == CONDITION, "Scientific condition changed")
    require(int(config["seed"]) == SEED, "Scientific seed changed")
    require(config["run_id"] == RUN_ID, "Scientific run ID changed")
    require(config["b00_seed71_authorized"] is True, "B00 seed 71 is not explicitly authorized")
    require(config["seed71_authorized"] is True, "Seed 71 authorization flag changed")
    design = config["scientific_design"]
    require(design["epochs"] == EPOCHS, "Epoch budget changed")
    require(design["input_size"] == 96, "B00 input size changed")
    require(design["batch"] == 16, "Batch changed")
    require(design["device"] == "cpu", "Device changed")
    require(design["amp"] is False, "AMP changed")
    require(design["deterministic"] is True, "Determinism changed")
    require(design["early_stopping"] is False, "Early stopping entered science")
    require(design["save_every_epoch"] is True, "Checkpoint schedule changed")
    require(design["augmentation"] == "none", "Augmentation entered B00")
    require(design["checkpoint_threshold_pairs"] == 570, "Evaluation grid changed")
    require(
        design["projected_total_minutes_including_fresh_checkpoint_evaluation"]
        == 68.85508927059729,
        "B00 total-time projection changed",
    )
    for key in (
        "repeat_authorized",
        "r160_seed71_authorized",
        "flips_seed71_authorized",
        "other_seed_authorized",
        "other_candidate_authorized",
        "split_rebuild_or_remap_authorized",
        "external_service_access_authorized",
        "final_event_access_authorized",
    ):
        require(config[key] is False, f"Unauthorized scope entered B00: {key}")

    parent_path = project_path(config["parent_preparation_config"])
    require(parent_path.is_file(), "Parent confirmation preparation is missing")
    require(
        sha256_file(parent_path) == config["expected_parent_preparation_sha256"],
        "Parent confirmation preparation changed",
    )
    parent = load_preparation_config(parent_path)
    validate_completed_seed59_sequence(config)

    state = read_json(STATE_PATH)
    current = state["current_candidate"]
    gate = state["current_phase12_confirmation_gate"]
    relative_config = path.relative_to(ROOT).as_posix()
    require(state["status"] == AUTHORIZED, "Operational B00 authorization state changed")
    require(current["logical_id"] == "Y8-UAV-R160-FLIPS-FIVE-SEED-CONFIRMATION", "Confirmation is not current")
    require(current["scientific_config"] == relative_config, "Operational scientific config changed")
    require(current["authorized_scientific_runs"] == [RUN_ID], "Operational run scope changed")
    require(current["scientific_training_authorized"] is True, "Operational state blocks B00")
    require(current["scientific_authorization_consumed"] is False, "Operational authorization was consumed")
    require(current["model_loading_authorized"] is True, "Operational state blocks model loading")
    require(current["current_run"] == RUN_ID, "Operational current run changed")
    require(gate["status"] == AUTHORIZED, "Phase-12 gate status changed")
    require(gate["scientific_training_authorized"] is True, "Phase-12 gate blocks B00")
    require(gate["future_runs_completed"] == 3, "The three seed-59 runs are not complete")
    require(state["final_event_must_remain_sealed"] is True, "Final-event seal changed")
    validate_existing_artifacts(config)
    return config, parent


def build_run_config(parent: Mapping[str, Any]) -> dict[str, Any]:
    return CONFIRMATION.build_b00(parent, build_prepared_run)


def validate_only(
    config: Mapping[str, Any], parent: Mapping[str, Any]
) -> dict[str, Any]:
    validate_frozen_evidence(parent)
    run = build_run_config(parent)
    rows, audit = yolo_baseline.validate_inputs(run)
    environment = yolo_baseline.environment_record(run)
    yolo_baseline.validate_environment(run, environment)
    require(len(rows) == 3242, "Full frozen population was not selected")
    require(audit["counts"] == {"TRAIN": 2270, "VALIDATION": 972}, "Frozen roles changed")
    require(audit["zero_augmentation"] is True, "B00 is not augmentation-free")
    require(audit["final_event_audit"]["sealed_references"] == 0, "Final event entered science")
    require(audit["source_data_reads_from_final_event"] == 0, "Final-event source was read")
    validate_existing_artifacts(config)
    return {
        "run": run,
        "rows": rows,
        "audit": audit,
        "environment": environment,
    }


def update_operational_state(
    status: str,
    consumed: bool,
    completed: bool,
    result: Mapping[str, Any] | None = None,
) -> None:
    state = read_json(STATE_PATH)
    current = state["current_candidate"]
    gate = state["current_phase12_confirmation_gate"]
    relative_config = DEFAULT_CONFIG.relative_to(ROOT).as_posix()
    state["status"] = status
    state["confirmation_execution_locked_until_separate_authorization"] = status != AUTHORIZED
    state["next_candidate_locked_until_current_closure"] = True
    state["next_candidate_locked_until_miguel_review"] = True
    next_gate = {
        AUTHORIZED: "RUN_EXACTLY_ONCE_WITH_STAGE_ALL_AND_RETURN_THE_B00_SEED71_HANDOFF",
        IN_PROGRESS: "B00_SEED71_IN_PROGRESS_DO_NOT_START_OR_AUTHORIZE_ANOTHER_RUN",
        COMPLETE: "MIGUEL_REVIEWS_B00_SEED71_BEFORE_SEPARATELY_AUTHORIZING_R160_SEED71",
        FAILED: "RETURN_FAILURE_TO_MIGUEL_DO_NOT_RERUN",
    }[status]
    current.update(
        {
            "candidate_type": "PHASE12_SINGLE_SCIENTIFIC_CONTROL_RUN",
            "authorization_id": "Y8-UAV-B00-SEED71-SCIENTIFIC-AUTH-v1",
            "authorized_scope": "exactly B00 seed 71, 30 epochs, fourth and only current run",
            "scientific_config": relative_config,
            "authorized_scientific_runs": [RUN_ID],
            "scientific_training_authorized": status == AUTHORIZED,
            "scientific_authorization_consumed": consumed,
            "scientific_training_completed": completed,
            "scientific_sequence_completed": False,
            "model_loading_authorized": status == AUTHORIZED,
            "status": status,
            "current_run": None if completed else RUN_ID,
            "future_runs_completed": 4 if completed else 3,
            "next_gate": next_gate,
        }
    )
    gate.update(
        {
            "status": status,
            "scientific_config": relative_config,
            "authorized_scientific_runs": [RUN_ID],
            "scientific_training_authorized": status == AUTHORIZED,
            "scientific_authorization_consumed": consumed,
            "scientific_training_completed": completed,
            "model_loading_authorized": status == AUTHORIZED,
            "future_runs_completed": 4 if completed else 3,
            "current_run": None if completed else RUN_ID,
            "next_gate": current["next_gate"],
        }
    )
    if result is not None:
        current["b00_seed71_result"] = dict(result)
        gate["b00_seed71_result"] = dict(result)
    review = state["current_review_gate"]
    review.update(
        {
            "additional_seed_authorized": status == AUTHORIZED,
            "status": status,
            "formal_decision": "B00 SEED 71 IS A PAIRED REFERENCE; NO INDIVIDUAL PIPELINE DECISION",
            "required_action": current["next_gate"],
        }
    )
    state["next_family_after_current_if_separately_authorized"] = (
        "ONLY R160 SEED 71 MAY BE PREPARED NEXT, AFTER MIGUEL REVIEWS B00 AND AUTHORIZES IT SEPARATELY"
    )
    write_json(STATE_PATH, state)


def consume_authorization(config_path: Path, config: dict[str, Any]) -> None:
    CONFIRMATION.consume_authorization(config_path, config, update_operational_state)


def complete_authorization(
    config_path: Path,
    config: dict[str, Any],
    result: Mapping[str, Any],
) -> None:
    CONFIRMATION.complete_authorization(config_path, config, result, update_operational_state)


def mark_failed(config_path: Path, error: Exception) -> None:
    CONFIRMATION.mark_failed(config_path, error, update_operational_state)


def run_scientific(
    config_path: Path,
    config: dict[str, Any],
    parent: Mapping[str, Any],
) -> dict[str, Any]:
    validated = validate_only(config, parent)
    output_root, report_root, _, handoff_report = artifact_paths(config)
    training, summary, sanitized = CONFIRMATION.train_and_evaluate(
        config_path, config, validated, consume_authorization,
    )
    pooled = sanitized["pooled_metrics"]
    class_metrics = {
        label: {
            "precision": values["precision"],
            "recall": values["recall"],
            "f1": values["f1"],
            "support": values["support"],
        }
        for label, values in pooled["class_metrics"].items()
    }
    result = {
        "status": "PASS",
        "authorization_id": config["authorization_id"],
        "condition": CONDITION,
        "seed": SEED,
        "run_id": RUN_ID,
        "scientific_epochs_completed": EPOCHS,
        "epoch_checkpoints": EPOCHS,
        "checkpoint_threshold_pairs_evaluated": 570,
        "selected_epoch": sanitized["selected_checkpoint"]["epoch"],
        "selected_confidence_threshold": sanitized["selected_checkpoint"]["confidence_threshold"],
        "training_wall_minutes": sanitized["training"]["wall_minutes"],
        "macro_f1": pooled["macro_f1"],
        "weighted_f1": pooled["weighted_f1"],
        "balanced_accuracy": pooled["balanced_accuracy"],
        "combined_major_destroyed_recall": pooled["combined_major_destroyed_recall"],
        "dangerous_false_negative_count": pooled["dangerous_false_negative_count"],
        "class_metrics": class_metrics,
        "all_scientific_checks_pass": all(sanitized["checks"].values()),
        "individual_pipeline_decision": "NONE_PAIRED_REFERENCE_ONLY",
        "scientific_authorization_consumed": True,
        "b00_seed71_run": True,
        "r160_seed71_run": False,
        "flips_seed71_run": False,
        "seed71_run": True,
        "repeat_authorized": False,
        "laura_references": 0,
        "laura_source_reads": 0,
        "summary_report": (report_root / "summary.json").relative_to(ROOT).as_posix(),
        "summary_report_sha256": sha256_file(report_root / "summary.json"),
        "claim_boundary": parent["datasets"]["interpretation_boundary"],
        "next_gate": "MIGUEL_REVIEWS_B00_SEED71_BEFORE_SEPARATELY_AUTHORIZING_R160_SEED71",
    }
    write_json(handoff_report, result)
    complete_authorization(config_path, config, result)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--stage", choices=("validate", "all"), default="validate")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    config, parent = load_authorization(config_path)
    if args.stage == "validate":
        validated = validate_only(config, parent)
        result = {
            "status": "PASS_AUTHORIZED_ZERO_EPOCH_PREFLIGHT",
            "authorization_id": config["authorization_id"],
            "condition": CONDITION,
            "seed": SEED,
            "samples": validated["audit"]["total"],
            "train": validated["audit"]["counts"]["TRAIN"],
            "validation": validated["audit"]["counts"]["VALIDATION"],
            "scientific_epochs_authorized": EPOCHS,
            "models_loaded": 0,
            "epochs_started": 0,
            "scientific_metrics_authorized": True,
            "zero_augmentation": True,
            "b00_seed71_authorized": True,
            "r160_seed71_authorized": False,
            "flips_seed71_authorized": False,
            "seed71_authorized": True,
            "repeat_authorized": False,
            "laura_references": 0,
            "laura_source_reads": 0,
            "next_gate": config["next_gate"],
        }
        logger.info("B00_SEED71_SCIENTIFIC_PREFLIGHT_BEGIN")
        logger.info(json.dumps(result, indent=2, sort_keys=True))
        logger.info("B00_SEED71_SCIENTIFIC_PREFLIGHT_END")
        return
    try:
        result = run_scientific(config_path, config, parent)
    except Exception as exc:
        mark_failed(config_path, exc)
        raise
    logger.info("B00_SEED71_SCIENTIFIC_HANDOFF_BEGIN")
    logger.info(json.dumps(result, indent=2, sort_keys=True))
    logger.info("B00_SEED71_SCIENTIFIC_HANDOFF_END")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        logger.error("B00_SEED71_SCIENTIFIC_FAILURE_HANDOFF_BEGIN")
        logger.info(
            json.dumps(
                {
                    "status": "FAIL",
                    "condition": CONDITION,
                    "seed": SEED,
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                    "instruction": "DO_NOT_RERUN_RETURN_THIS_BLOCK",
                },
                indent=2,
                sort_keys=True,
            )
        )
        logger.error("B00_SEED71_SCIENTIFIC_FAILURE_HANDOFF_END")
        raise
