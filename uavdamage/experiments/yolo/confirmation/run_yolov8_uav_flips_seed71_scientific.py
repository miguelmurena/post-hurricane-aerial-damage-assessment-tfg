#!/usr/bin/env python3
"""Run exactly one authorized 30-epoch R160+flips seed-71 comparison."""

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
    load_preparation_config,
    validate_frozen_evidence,
)
from uavdamage.experiments.yolo.run_yolov8_uav_r160_flips_five_seed_scientific import (
    five_seed_confirmation,
    paired_comparison,
    runtime_run,
    summary_row,
)

logger = get_logger(__name__)

shared = yolo_baseline  # Historical module alias.


DEFAULT_CONFIG = ROOT / "configs/yolov8_uav_flips_seed71_scientific.json"
STATE_PATH = ROOT / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json"
CONDITION = "Y8-UAV-A01-FLIPS-HV-R160"
CONTROL = "Y8-UAV-R160"
SEED = 71
EPOCHS = 30
RUN_ID = "Y8-UAV-A01-FLIPS-HV-R160__flips_hv__seed71"
AUTHORIZATION_ID = "Y8-UAV-FLIPS-SEED71-SCIENTIFIC-AUTH-v1"
AUTHORIZED = "FLIPS_SEED71_SCIENTIFIC_AUTHORIZED_NOT_STARTED"
IN_PROGRESS = "FLIPS_SEED71_SCIENTIFIC_IN_PROGRESS_AUTHORIZATION_CONSUMED"
COMPLETE = "FLIPS_SEED71_SCIENTIFIC_COMPLETE_WAITING_MIGUEL_REVIEW"
FAILED = "FLIPS_SEED71_SCIENTIFIC_FAILED_AUTHORIZATION_CONSUMED"

CONFIRMATION = Confirmation(
    "flips", CONDITION, SEED, RUN_ID, AUTHORIZED, IN_PROGRESS, COMPLETE, FAILED,
)
artifact_paths = CONFIRMATION.artifact_paths


def validate_superseded_broad_authorization(config: Mapping[str, Any]) -> None:
    path = project_path(config["superseded_broad_authorization_config"])
    require(path.is_file(), "Superseded broad authorization record is missing")
    broad = read_json(path)
    require(
        broad["status"] == "SUPERSEDED_BY_B00_SEED59_ONLY_AUTHORIZATION",
        "The broad six-run authorization is not safely superseded",
    )
    require(broad["scientific_training_authorized"] is False, "Broad training is executable")
    require(broad["scientific_metrics_authorized"] is False, "Broad metrics scope is active")


def validate_r160_control(config: Mapping[str, Any]) -> dict[str, Any]:
    authorization_path = project_path(config["previous_r160_authorization_config"])
    summary_path = project_path(config["previous_r160_summary"])
    handoff_path = project_path(config["previous_r160_handoff"])
    five_seed_path = project_path(config["r160_five_seed_report"])
    require(authorization_path.is_file(), "R160 seed-71 authorization record is missing")
    require(summary_path.is_file(), "R160 seed-71 control summary is missing")
    require(handoff_path.is_file(), "R160 seed-71 handoff is missing")
    require(five_seed_path.is_file(), "R160 five-seed confirmation is missing")
    require(
        sha256_file(authorization_path)
        == config["expected_r160_seed71_authorization_config_sha256"],
        "R160 seed-71 authorization record changed",
    )
    require(
        sha256_file(summary_path) == config["expected_r160_seed71_summary_sha256"],
        "R160 seed-71 control summary changed",
    )
    require(
        sha256_file(handoff_path) == config["expected_r160_seed71_handoff_sha256"],
        "R160 seed-71 handoff changed",
    )
    require(
        sha256_file(five_seed_path) == config["expected_r160_five_seed_report_sha256"],
        "R160 five-seed confirmation changed",
    )
    authorization = read_json(authorization_path)
    require(
        authorization["status"]
        == "R160_SEED71_SCIENTIFIC_COMPLETE_WAITING_MIGUEL_REVIEW",
        "R160 seed-71 control is not complete",
    )
    require(authorization["authorization_consumed"] is True, "R160 authorization is reusable")
    require(authorization["scientific_training_completed"] is True, "R160 training is incomplete")
    summary = read_json(summary_path)
    require(summary["status"] == "COMPLETE", "R160 seed-71 summary is incomplete")
    require(summary["experiment_id"] == CONTROL, "R160 control condition changed")
    require(summary["training"]["seed"] == SEED, "R160 control seed changed")
    require(all(summary["checks"].values()), "An R160 seed-71 scientific check failed")
    require(read_json(five_seed_path)["decision"] == "KEEP", "R160 is not five-seed KEEP")
    return summary


def validate_existing_artifacts(config: Mapping[str, Any]) -> None:
    output_root, report_root, failure_report, handoff_report, comparison_report = artifact_paths(config)
    require(not output_root.exists(), "Flips seed-71 output already exists; retry is not authorized")
    require(not report_root.exists(), "Flips seed-71 report already exists; retry is not authorized")
    require(not failure_report.exists(), "A prior flips seed-71 attempt already failed")
    require(not handoff_report.exists(), "Flips seed-71 handoff already exists")
    require(not comparison_report.exists(), "Flips seed-71 comparison already exists")


def validate_final_aggregation_inputs(parent: Mapping[str, Any]) -> None:
    artifacts = parent["future_artifacts"]["71"]
    for key in ("b00_output", "b00_report", "r160_output", "r160_report"):
        require(
            project_path(artifacts[key]).exists(),
            f"Required seed-71 artifact is missing: {key}",
        )
    for key in ("flips_output", "flips_report"):
        require(
            not project_path(artifacts[key]).exists(),
            f"Flips seed-71 artifact exists: {key}",
        )
    require(
        project_path(parent["future_artifacts"]["r160_five_seed_report"]).is_file(),
        "R160 five-seed report is missing",
    )
    require(
        not project_path(parent["future_artifacts"]["flips_five_seed_report"]).exists(),
        "Flips five-seed report already exists",
    )


def validate_required_prior_artifacts(config: Mapping[str, Any]) -> None:
    for evidence in config["required_completed_prior_artifacts"]:
        path = project_path(evidence["path"])
        require(path.is_file(), f"Required prior artifact is missing: {evidence['path']}")
        require(
            sha256_file(path) == evidence["sha256"],
            f"Required prior artifact changed: {evidence['path']}",
        )


def load_authorization(
    path: Path = DEFAULT_CONFIG,
) -> tuple[dict[str, Any], dict[str, Any]]:
    config = read_json(path)
    require(active_branch() == "miguel/uav-preprocessing", "Wrong active Git branch")
    require(config["authorization_id"] == AUTHORIZATION_ID, "Flips authorization ID changed")
    require(config["authorization_date"] == "2026-09-01", "Authorization date changed")
    require(config["authorized_by"] == "Miguel", "Scientific approver changed")
    require(config["status"] == AUTHORIZED, "Flips seed-71 scientific status changed")
    require(config["scientific_training_authorized"] is True, "Flips science is not authorized")
    require(config["scientific_metrics_authorized"] is True, "Scientific metrics are locked")
    require(config["authorization_consumed"] is False, "Flips authorization was consumed")
    require(config["scientific_training_completed"] is False, "Flips science is already complete")
    require(config["model_loading_authorized"] is True, "Model loading is not authorized")
    require(config["condition"] == CONDITION, "Scientific condition changed")
    require(int(config["seed"]) == SEED, "Scientific seed changed")
    require(config["run_id"] == RUN_ID, "Scientific run ID changed")

    design = config["scientific_design"]
    require(design["epochs"] == EPOCHS, "Epoch budget changed")
    require(design["input_size"] == 160, "Flips input size changed")
    require(design["batch"] == 16, "Batch changed")
    require(design["device"] == "cpu", "Device changed")
    require(design["amp"] is False, "AMP changed")
    require(design["deterministic"] is True, "Determinism changed")
    require(design["early_stopping"] is False, "Early stopping entered science")
    require(design["save_every_epoch"] is True, "Checkpoint schedule changed")
    require(design["checkpoint_threshold_pairs"] == 570, "Evaluation grid changed")
    require(
        design["projected_total_minutes_including_fresh_checkpoint_evaluation"]
        == 55.39059086597223,
        "Flips total-time projection changed",
    )
    profile = config["flips_profile"]
    require(profile["application_scope"] == "train_only", "Flips scope changed")
    require(profile["horizontal_probability"] == 0.5, "Horizontal probability changed")
    require(profile["vertical_probability"] == 0.5, "Vertical probability changed")
    require(profile["independent_axis_draws"] is True, "Flip axes are no longer independent")
    require(profile["interpolation"] == "none", "Interpolation entered flips")
    require(profile["validation_augmentation"] == "none", "Validation augmentation entered")
    for key in (
        "repeat_authorized",
        "b00_seed71_authorized",
        "r160_seed71_authorized",
        "other_seed_authorized",
        "other_candidate_authorized",
        "split_rebuild_or_remap_authorized",
        "external_service_access_authorized",
        "final_event_access_authorized",
    ):
        require(config[key] is False, f"Unauthorized scope entered flips: {key}")
    require(config["flips_seed71_authorized"] is True, "Flips seed 71 is not authorized")
    require(config["seed71_authorized"] is True, "Seed 71 authorization is missing")

    parent_path = project_path(config["parent_preparation_config"])
    require(parent_path.is_file(), "Parent confirmation preparation is missing")
    require(
        sha256_file(parent_path) == config["expected_parent_preparation_sha256"],
        "Parent confirmation preparation changed",
    )
    parent = load_preparation_config(parent_path)
    require(
        config["artifacts"]["flips_five_seed_report"]
        == parent["future_artifacts"]["flips_five_seed_report"],
        "Flips five-seed report destination changed",
    )
    validate_superseded_broad_authorization(config)
    validate_required_prior_artifacts(config)
    validate_r160_control(config)

    state = read_json(STATE_PATH)
    current = state["current_candidate"]
    gate = state["current_phase12_confirmation_gate"]
    relative_config = path.relative_to(ROOT).as_posix()
    require(state["status"] == AUTHORIZED, "Operational flips authorization state changed")
    require(
        current["logical_id"] == "Y8-UAV-R160-FLIPS-FIVE-SEED-CONFIRMATION",
        "Confirmation is not current",
    )
    require(current["scientific_config"] == relative_config, "Operational config changed")
    require(current["authorization_id"] == AUTHORIZATION_ID, "Operational authorization ID changed")
    require(current["authorized_scientific_runs"] == [RUN_ID], "Operational run scope changed")
    require(current["scientific_training_authorized"] is True, "Operational state blocks flips")
    require(current["scientific_authorization_consumed"] is False, "Authorization was consumed")
    require(current["model_loading_authorized"] is True, "Operational state blocks model loading")
    require(current["current_run"] == RUN_ID, "Operational current run changed")
    require(current["future_runs_completed"] == 5, "Completed prior-run count changed")
    require(gate["status"] == AUTHORIZED, "Phase-12 gate status changed")
    require(gate["authorization_id"] == AUTHORIZATION_ID, "Phase-12 authorization ID changed")
    require(gate["scientific_training_authorized"] is True, "Phase-12 gate blocks flips")
    require(gate["future_runs_completed"] == 5, "Phase-12 completion count changed")
    require(state["final_event_must_remain_sealed"] is True, "Final-event seal changed")
    validate_existing_artifacts(config)
    validate_final_aggregation_inputs(parent)
    return config, parent


def build_run_config(parent: Mapping[str, Any]) -> dict[str, Any]:
    return CONFIRMATION.build_flips(parent, runtime_run, CONTROL, AUTHORIZATION_ID)


def validate_only(
    config: Mapping[str, Any], parent: Mapping[str, Any]
) -> dict[str, Any]:
    validate_frozen_evidence(parent)
    validate_required_prior_artifacts(config)
    validate_r160_control(config)
    run = build_run_config(parent)
    rows, audit = yolo_baseline.validate_inputs(run)
    environment = yolo_baseline.environment_record(run)
    yolo_baseline.validate_environment(run, environment)
    require(len(rows) == 3242, "Full frozen population was not selected")
    require(audit["counts"] == {"TRAIN": 2270, "VALIDATION": 972}, "Frozen roles changed")
    require(audit["final_event_audit"]["sealed_references"] == 0, "Final event entered science")
    require(audit["source_data_reads_from_final_event"] == 0, "Final-event source was read")
    validate_existing_artifacts(config)
    validate_final_aggregation_inputs(parent)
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
        AUTHORIZED: "RUN_EXACTLY_ONCE_WITH_STAGE_ALL_AND_RETURN_THE_FLIPS_SEED71_HANDOFF",
        IN_PROGRESS: "WAIT_FOR_FLIPS_SEED71_HANDOFF_DO_NOT_START_ANOTHER_RUN",
        COMPLETE: "MIGUEL_REVIEWS_R160_AND_FLIPS_FIVE_SEED_DECISIONS_BEFORE_FREEZING_PIPELINE",
        FAILED: "RETURN_FAILURE_TO_MIGUEL_DO_NOT_RERUN",
    }[status]
    current.update(
        {
            "authorization_date": "2026-09-01",
            "authorization_id": AUTHORIZATION_ID,
            "authorized_scope": (
                "exactly R160 horizontal/vertical flips seed 71, 30 epochs, sixth and final confirmation "
                "run"
            ),
            "candidate_type": "PHASE12_SINGLE_SCIENTIFIC_CANDIDATE_RUN",
            "scientific_config": relative_config,
            "authorized_scientific_runs": [RUN_ID],
            "scientific_training_authorized": status == AUTHORIZED,
            "scientific_authorization_consumed": consumed,
            "scientific_training_completed": completed,
            "scientific_sequence_completed": completed,
            "model_loading_authorized": status == AUTHORIZED,
            "status": status,
            "current_run": None if completed else RUN_ID,
            "future_runs_completed": 6 if completed else 5,
            "next_gate": next_gate,
        }
    )
    gate.update(
        {
            "authorization_id": AUTHORIZATION_ID,
            "status": status,
            "scientific_config": relative_config,
            "authorized_scientific_runs": [RUN_ID],
            "scientific_training_authorized": status == AUTHORIZED,
            "scientific_authorization_consumed": consumed,
            "scientific_training_completed": completed,
            "model_loading_authorized": status == AUTHORIZED,
            "future_runs_completed": 6 if completed else 5,
            "current_run": None if completed else RUN_ID,
            "next_gate": next_gate,
        }
    )
    if result is not None and status == COMPLETE:
        current["flips_seed71_result"] = dict(result)
        gate["flips_seed71_result"] = dict(result)
    elif result is not None and status == FAILED:
        current["flips_seed71_failure"] = dict(result)
        gate["flips_seed71_failure"] = dict(result)
    state["current_review_gate"].update(
        {
            "status": status,
            "additional_seed_authorized": status == AUTHORIZED,
            "keep_allowed": True,
            "flips_keep_allowed": bool(
                result and result.get("five_seed_flips_decision") == "KEEP"
            ) if status == COMPLETE else False,
            "formal_decision": (
                f"R160 KEEP VS B00; FLIPS {result['five_seed_flips_decision']} VS R160; PIPELINE REVIEW REQUIRED"
                if status == COMPLETE and result is not None
                else "R160 KEEP VS B00; FLIPS FIVE-SEED CONFIRMATION AUTHORIZED; RESULT PENDING"
                if status in {AUTHORIZED, IN_PROGRESS}
                else "FLIPS SEED 71 FAILED; NO RETRY AUTHORIZED"
            ),
            "required_action": next_gate,
        }
    )
    state["next_family_after_current_if_separately_authorized"] = (
        "NO FURTHER CONFIRMATION RUN; MIGUEL MUST REVIEW BOTH FIVE-SEED DECISIONS BEFORE FREEZING THE PIPELINE"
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
    output_root, report_root, _, handoff_report, comparison_report = artifact_paths(config)
    training, summary, sanitized = CONFIRMATION.train_and_evaluate(
        config_path, config, validated, consume_authorization,
    )

    candidate = summary_row(sanitized)
    control = summary_row(validate_r160_control(config))
    comparison = paired_comparison(candidate, control)
    write_json(comparison_report, comparison)
    validate_frozen_evidence(parent)
    flips_five_seed = five_seed_confirmation(parent, CONDITION, CONTROL)
    flips_five_seed_report = project_path(
        parent["future_artifacts"]["flips_five_seed_report"]
    )
    write_json(flips_five_seed_report, flips_five_seed)
    r160_five_seed = read_json(project_path(config["r160_five_seed_report"]))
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
    deltas = comparison["metrics"]
    result = {
        "status": "PASS",
        "authorization_id": config["authorization_id"],
        "condition": CONDITION,
        "control_condition": CONTROL,
        "seed": SEED,
        "run_id": RUN_ID,
        "scientific_epochs_completed": EPOCHS,
        "epoch_checkpoints": EPOCHS,
        "checkpoint_threshold_pairs_evaluated": 570,
        "selected_epoch": sanitized["selected_checkpoint"]["epoch"],
        "selected_confidence_threshold": sanitized["selected_checkpoint"]["confidence_threshold"],
        "training_wall_minutes": sanitized["training"]["wall_minutes"],
        "equal_source_macro_f1": candidate["equal_source_macro_f1"],
        "equal_source_macro_f1_delta_vs_r160": deltas["equal_source_macro_f1"]["delta"],
        "macro_f1": pooled["macro_f1"],
        "macro_f1_delta_vs_r160": deltas["pooled_macro_f1"]["delta"],
        "weighted_f1": pooled["weighted_f1"],
        "weighted_f1_delta_vs_r160": deltas["pooled_weighted_f1"]["delta"],
        "balanced_accuracy": pooled["balanced_accuracy"],
        "balanced_accuracy_delta_vs_r160": deltas["balanced_accuracy"]["delta"],
        "combined_major_destroyed_recall": pooled["combined_major_destroyed_recall"],
        "major_recall_delta_vs_r160": deltas["major_recall"]["delta"],
        "destroyed_recall_delta_vs_r160": deltas["destroyed_recall"]["delta"],
        "dangerous_false_negative_count": pooled["dangerous_false_negative_count"],
        "dangerous_false_negative_delta_vs_r160": deltas["dangerous_false_negative_count"]["delta"],
        "building_coverage_delta_vs_r160": deltas["building_coverage"]["delta"],
        "ignore_aware_dice_delta_vs_r160": deltas["ignore_aware_dice"]["delta"],
        "ignore_aware_foreground_mean_iou_delta_vs_r160": deltas["ignore_aware_foreground_mean_iou"]["delta"],
        "ignore_aware_mask_map50_95_delta_vs_r160": deltas["ignore_aware_mask_map50_95"]["delta"],
        "class_metrics": class_metrics,
        "source_macro_f1_delta_vs_r160": comparison["source_macro_f1_delta"],
        "all_scientific_checks_pass": all(sanitized["checks"].values()),
        "individual_pipeline_decision": "NONE_AWAITING_MIGUEL_PIPELINE_REVIEW",
        "five_seed_flips_decision": flips_five_seed["decision"],
        "flips_five_seed_mean_primary_delta": flips_five_seed["mean_primary_delta"],
        "flips_five_seed_primary_ci95": flips_five_seed["primary_delta_interval"],
        "flips_five_seed_mean_major_recall_delta": flips_five_seed["mean_major_recall_delta"],
        "flips_five_seed_mean_destroyed_recall_delta": flips_five_seed["mean_destroyed_recall_delta"],
        "flips_five_seed_mean_dangerous_false_negative_delta": flips_five_seed["mean_dangerous_false_negative_delta"],
        "flips_five_seed_mean_source_macro_f1_delta": flips_five_seed["mean_source_macro_f1_delta"],
        "flips_five_seed_confirmation_checks": flips_five_seed["confirmation_checks"],
        "r160_five_seed_decision": r160_five_seed["decision"],
        "scientific_authorization_consumed": True,
        "b00_seed71_complete": True,
        "r160_seed71_complete": True,
        "flips_seed71_run": True,
        "seed71_run": True,
        "repeat_authorized": False,
        "laura_references": 0,
        "laura_source_reads": 0,
        "summary_report": (report_root / "summary.json").relative_to(ROOT).as_posix(),
        "summary_report_sha256": sha256_file(report_root / "summary.json"),
        "comparison_report": comparison_report.relative_to(ROOT).as_posix(),
        "comparison_report_sha256": sha256_file(comparison_report),
        "flips_five_seed_report": flips_five_seed_report.relative_to(ROOT).as_posix(),
        "flips_five_seed_report_sha256": sha256_file(flips_five_seed_report),
        "claim_boundary": parent["datasets"]["interpretation_boundary"],
        "next_gate": "MIGUEL_REVIEWS_R160_AND_FLIPS_FIVE_SEED_DECISIONS_BEFORE_FREEZING_PIPELINE",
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
            "control_condition": CONTROL,
            "seed": SEED,
            "samples": validated["audit"]["total"],
            "train": validated["audit"]["counts"]["TRAIN"],
            "validation": validated["audit"]["counts"]["VALIDATION"],
            "scientific_epochs_authorized": EPOCHS,
            "checkpoint_threshold_pairs_authorized": 570,
            "projected_training_minutes": config["scientific_design"][
                "projected_training_minutes_mean_seeds17_29_43"
            ],
            "projected_total_minutes_including_fresh_checkpoint_evaluation": config["scientific_design"][
                "projected_total_minutes_including_fresh_checkpoint_evaluation"
            ],
            "models_loaded": 0,
            "epochs_started": 0,
            "scientific_metrics_authorized": True,
            "horizontal_flip_probability": 0.5,
            "vertical_flip_probability": 0.5,
            "independent_axis_draws": True,
            "train_only_augmentation": True,
            "validation_augmentation": "none",
            "b00_seed71_complete": True,
            "r160_seed71_complete": True,
            "flips_seed71_authorized": True,
            "seed71_authorized": True,
            "repeat_authorized": False,
            "laura_references": 0,
            "laura_source_reads": 0,
            "next_gate": config["next_gate"],
        }
        logger.info("FLIPS_SEED71_SCIENTIFIC_PREFLIGHT_BEGIN")
        logger.info(json.dumps(result, indent=2, sort_keys=True))
        logger.info("FLIPS_SEED71_SCIENTIFIC_PREFLIGHT_END")
        return
    try:
        result = run_scientific(config_path, config, parent)
    except Exception as exc:
        mark_failed(config_path, exc)
        raise
    logger.info("FLIPS_SEED71_SCIENTIFIC_HANDOFF_BEGIN")
    logger.info(json.dumps(result, indent=2, sort_keys=True))
    logger.info("FLIPS_SEED71_SCIENTIFIC_HANDOFF_END")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        logger.error("FLIPS_SEED71_SCIENTIFIC_FAILURE_HANDOFF_BEGIN")
        logger.info(
            json.dumps(
                {
                    "status": "FAIL",
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                    "retry_authorized": False,
                },
                indent=2,
                sort_keys=True,
            )
        )
        logger.error("FLIPS_SEED71_SCIENTIFIC_FAILURE_HANDOFF_END")
        raise
