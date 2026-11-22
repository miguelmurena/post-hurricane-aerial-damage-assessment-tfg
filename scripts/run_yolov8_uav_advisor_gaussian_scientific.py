#!/usr/bin/env python3
"""Validate or run one authorized 30-epoch Gaussian-noise experiment."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

try:
    from scripts import run_yolov8_uav_advisor_rot3_scientific as base
    from scripts import run_yolov8_uav_phase9_baseline as shared
    from scripts.yolov8_uav_advisor_augmentations import (
        PROTOCOL_VERSION,
        validate_profile,
    )
except ImportError:  # Support ``python scripts/...py``.
    import run_yolov8_uav_advisor_rot3_scientific as base
    import run_yolov8_uav_phase9_baseline as shared
    from yolov8_uav_advisor_augmentations import (
        PROTOCOL_VERSION,
        validate_profile,
    )


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/yolov8_uav_advisor_gaussian_scientific.json"
BASELINE_CONFIG = ROOT / "configs/yolov8_uav_phase9_baseline.json"
STATE_PATH = ROOT / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json"
CANDIDATE_ID = "Y8-UAV-A07-GAUSSIAN-R160"
EPOCHS = 30
AUTHORIZED_CONFIG_STATUS = "SCIENTIFIC_RUN_SEED17_AUTHORIZED_NOT_STARTED"
PREFLIGHT_CONFIG_STATUS = "SCIENTIFIC_PREFLIGHT_PASS_READY_FOR_MIGUEL_TERMINAL_EXECUTION"
AUTHORIZED_STATE = "ADVISOR_GAUSSIAN_SCIENTIFIC_AUTHORIZED_NOT_STARTED"
PREFLIGHT_STATE = (
    "ADVISOR_GAUSSIAN_SCIENTIFIC_PREFLIGHT_PASS_READY_FOR_MIGUEL_TERMINAL_EXECUTION"
)


require = base.require
project_path = base.project_path
sha256_file = base.sha256_file
write_json = base.write_json
active_branch = base.active_branch
summary_for_comparison = base.summary_for_comparison
compare_to_r160 = base.compare_to_r160


def run_id() -> str:
    return f"{CANDIDATE_ID}__gaussian__seed17"


def comparison_filename() -> str:
    return "comparison_to_r160_seed17.json"


def artifact_paths(config: dict[str, Any]) -> tuple[Path, Path, Path]:
    artifacts = config["artifacts"]
    return (
        project_path(artifacts["output_root"]),
        project_path(artifacts["report_root"]),
        project_path(artifacts["failure_report"]),
    )


def validate_existing_output_state(config: dict[str, Any]) -> None:
    output_root, report_root, failure_report = artifact_paths(config)
    require(
        not output_root.exists(),
        "Gaussian scientific output already exists; repetition is not authorized",
    )
    require(
        not (report_root / "summary.json").exists(),
        "Gaussian scientific summary already exists",
    )
    require(
        not (report_root / comparison_filename()).exists(),
        "Gaussian R160 scientific comparison already exists",
    )
    require(
        not failure_report.exists(),
        "A prior Gaussian scientific attempt already consumed authorization",
    )


def validate_evidence(config: dict[str, Any]) -> None:
    timing_config_path = project_path(config["timing_config"])
    timing_report_path = project_path(config["timing_report"])
    require(timing_config_path.is_file(), "Completed Gaussian timing config is missing")
    require(timing_report_path.is_file(), "Completed Gaussian timing report is missing")
    require(
        sha256_file(timing_config_path) == config["expected_timing_config_sha256"],
        "Completed Gaussian timing config changed",
    )
    require(
        sha256_file(timing_report_path) == config["expected_timing_report_sha256"],
        "Completed Gaussian timing report changed",
    )
    timing_config = json.loads(timing_config_path.read_text(encoding="utf-8"))
    timing_report = json.loads(timing_report_path.read_text(encoding="utf-8"))
    require(
        timing_config["status"] == "TIMING_EPOCH_COMPLETE_WAITING_MIGUEL_TIME_REVIEW",
        "Gaussian timing config is not complete",
    )
    require(timing_config["timing_authorization_consumed"] is True, "Timing permission changed")
    require(timing_config["timing_epoch_completed"] is True, "Timing epoch is incomplete")
    require(timing_config["scientific_training_authorized"] is False, "Timing config unlocked science")
    require(timing_config["profile"] == config["profile"], "Gaussian profile changed after timing")
    require(timing_report["status"] == "PASS", "Gaussian timing did not pass")
    require(timing_report["complete_timing_epochs"] == 1, "Timing epoch count changed")
    require(timing_report["seed"] == 17, "Timing seed changed")
    require(timing_report["train_samples"] == 2270, "Timing TRAIN count changed")
    require(timing_report["validation_samples"] == 972, "Timing VALIDATION count changed")
    require(
        timing_report["projected_30_epoch_minutes"] == 48.410999999999994,
        "Timing projection changed",
    )
    require(timing_report["metrics_extracted_to_timing_report"] is False, "Timing metrics entered science")
    require(timing_report["metrics_interpreted"] is False, "Timing metrics were interpreted")
    require(all(timing_report["checks"].values()), "A Gaussian timing safety check failed")
    require(
        config["scientific_authorization"]["timing_projection_training_minutes"]
        == timing_report["projected_30_epoch_minutes"],
        "Authorized timing projection changed",
    )

    dataset = config["dataset"]
    require(
        sha256_file(project_path(dataset["dataset_yaml"]))
        == dataset["expected_dataset_yaml_sha256"],
        "R160 dataset YAML changed",
    )
    control = config["control"]
    control_path = project_path(control["summary"])
    require(control_path.is_file(), "Frozen R160 seed-17 control is missing")
    require(
        sha256_file(control_path) == control["expected_summary_sha256"],
        "Frozen R160 seed-17 control changed",
    )
    control_summary = json.loads(control_path.read_text(encoding="utf-8"))
    require(control_summary["status"] == "COMPLETE", "R160 control is incomplete")
    require(control_summary["experiment_id"] == "Y8-UAV-R160", "R160 control ID changed")
    require(control_summary["training"]["seed"] == 17, "R160 control seed changed")

    gate_source = project_path(config["decision_gates"]["source"])
    require(gate_source.is_file(), "Frozen decision gates are missing")
    require(
        sha256_file(gate_source) == config["decision_gates"]["expected_source_sha256"],
        "Frozen decision gates changed",
    )


def load_candidate(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    require(active_branch() == "miguel/uav-preprocessing", "Wrong active Git branch")
    require(config["candidate_id"] == CANDIDATE_ID, "Scientific candidate changed")
    require(config["control"]["experiment_id"] == "Y8-UAV-R160", "R160 control changed")
    require(config["protocol_id"] == "Y8-UAV-PROTOCOL-v1", "Protocol changed")
    require(config["transform_protocol_version"] == PROTOCOL_VERSION, "Transform protocol changed")
    require(
        config["status"] in {AUTHORIZED_CONFIG_STATUS, PREFLIGHT_CONFIG_STATUS},
        "Gaussian scientific status changed",
    )
    require(config["scientific_training_authorized"] is True, "Scientific run is not authorized")
    require(config["scientific_authorization_consumed"] is False, "Scientific permission was consumed")
    require(config["scientific_training_completed"] is False, "Scientific run is complete")
    require(config["allowed_scientific_epochs"] == EPOCHS, "Scientific epoch count changed")
    require(config["allowed_scientific_seed"] == 17, "Scientific seed changed")
    require(config["scientific_candidate_metrics_may_be_viewed"] is True, "Scientific metrics are locked")
    require(config["timing_candidate_metrics_may_be_viewed"] is False, "Timing metrics were unlocked")
    require(config["later_seed_authorized"] is False, "Another seed entered scope")
    require(config["repeat_authorized"] is False, "A repetition entered scope")
    require(config["next_candidate_preparation_authorized"] is False, "Another candidate entered scope")
    require(config["external_search_authorized"] is False, "External search entered scope")
    require(config["external_service_access_authorized"] is False, "External service entered scope")
    require(config["final_event_access_authorized"] is False, "Final event entered scope")
    require(config["completed_scientific_seeds"] == [], "A prior Gaussian seed entered scope")
    require(config["decision_gates"]["one_seed_keep_allowed"] is False, "One seed could KEEP")

    authorization = config["scientific_authorization"]
    require(authorization["approved_by"] == "Miguel", "Scientific approver changed")
    require(authorization["approval_date"] == "2026-08-24", "Approval date changed")
    require(authorization["epochs"] == EPOCHS and authorization["seed"] == 17, "Authorization changed")
    require(authorization["device"] == "cpu", "Scientific device changed")
    require(authorization["input_size"] == 160, "Scientific input size changed")
    require(authorization["batch"] == 16, "Scientific batch changed")
    require(authorization["train_samples"] == 2270, "Authorized TRAIN count changed")
    require(authorization["validation_samples"] == 972, "Authorized VALIDATION count changed")
    require(authorization["control"] == "Y8-UAV-R160", "Authorized control changed")
    require(authorization["scientific_metrics_may_be_viewed"] is True, "Scientific metrics not authorized")
    require(authorization["all_30_checkpoints_evaluated"] is True, "Evaluation scope changed")
    require(authorization["checkpoint_threshold_pairs"] == 570, "Threshold grid changed")
    require(authorization["one_seed_keep_allowed"] is False, "One seed could produce KEEP")
    require(authorization["retry_authorized"] is False, "A retry was authorized")
    require(authorization["other_seed_authorized"] is False, "Another seed was authorized")
    require(authorization["other_candidate_authorized"] is False, "Another candidate was authorized")
    require(authorization["gaussian_candidate_authorized"] is True, "Gaussian authorization changed")
    require(authorization["rot3_candidate_authorized"] is False, "ROT3 entered scope")
    require(authorization["flips_candidate_authorized"] is False, "Flips entered scope")
    require(authorization["final_event_access_authorized"] is False, "Final event was authorized")
    require(authorization["split_rebuild_or_remap_authorized"] is False, "Frozen split changed")
    validate_profile(config["profile"])
    require(config["profile"]["variant_id"] == CANDIDATE_ID, "Gaussian profile ID changed")
    require(config["profile"]["seed"] == 17, "Transform seed changed")
    require(config["profile"]["sigma_uint8"] == 2, "Gaussian sigma changed")
    validate_evidence(config)

    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    expected_state = (
        AUTHORIZED_STATE
        if config["status"] == AUTHORIZED_CONFIG_STATUS
        else PREFLIGHT_STATE
    )
    current = state["current_candidate"]
    require(state["status"] == expected_state, "Operational scientific state changed")
    require(current["logical_id"] == CANDIDATE_ID, "Gaussian is not the current candidate")
    require(current["config"] == str(path.relative_to(ROOT)), "State scientific config changed")
    require(current["scientific_training_authorized"] is True, "State does not authorize science")
    require(current["scientific_authorization_consumed"] is False, "State permission was consumed")
    require(current["scientific_training_completed"] is False, "State says science is complete")
    require(current["allowed_scientific_epochs"] == EPOCHS, "State epoch count changed")
    require(current["allowed_scientific_seed"] == 17, "State seed changed")
    require(current["scientific_candidate_metrics_may_be_viewed"] is True, "State metrics are locked")
    require(current["later_seed_authorized"] is False, "State authorized another seed")
    require(current["repeat_authorized"] is False, "State authorized repetition")
    require(current["final_event_access_authorized"] is False, "State authorized final event")
    require(current["next_candidate_preparation_authorized"] is False, "State authorized another candidate")
    require(state["next_candidate_locked_until_current_closure"] is True, "Next candidate is unlocked")
    require(state["next_candidate_locked_until_miguel_review"] is True, "Owner-review lock is missing")
    validate_existing_output_state(config)
    return config


def build_run_config(config: dict[str, Any]) -> dict[str, Any]:
    baseline = shared.load_config(BASELINE_CONFIG)
    run = copy.deepcopy(baseline)
    run.pop("completion", None)
    dataset = config["dataset"]
    output_root, report_root, _ = artifact_paths(config)
    run.update(
        {
            "experiment_id": CANDIDATE_ID,
            "run_id": run_id(),
            "phase": 11,
            "status": "SCIENTIFIC_RUN_SEED17_IN_PROGRESS",
            "dataset_id": dataset["dataset_id"],
            "dataset_summary": dataset["dataset_summary"],
            "materialized_manifest": dataset["materialized_manifest"],
            "dataset_yaml": dataset["dataset_yaml"],
            "expected_dataset_sha256": dataset["expected_dataset_sha256"],
            "expected_effective_assignment_sha256": dataset["expected_effective_assignment_sha256"],
            "expected_materialized_manifest_sha256": dataset["expected_materialized_manifest_sha256"],
            "expected_counts": copy.deepcopy(dataset["expected_counts"]),
            "output_root": str(output_root),
            "sanitized_report_root": str(report_root),
            "phase11_augmentation": copy.deepcopy(config["profile"]),
            "phase11_candidate": {
                "purpose": "SCIENTIFIC_SEED17",
                "control": "Y8-UAV-R160",
                "transform_protocol_version": PROTOCOL_VERSION,
                "metrics_used_for_scientific_selection": True,
                "model_metrics_prohibited": False,
                "scientific_training_authorized": True,
                "other_seed_authorized": False,
                "other_candidate_authorized": False,
                "final_event_access_authorized": False,
            },
            "phase11_screen": {
                "candidate_id": CANDIDATE_ID,
                "family": "UAV-A07",
                "control": "Y8-UAV-R160",
                "changed_variable": "TRAIN-only p=0.5 independent zero-mean Gaussian RGB noise at sigma 2/255 on alpha-valid pixels",
                "hypothesis": config["profile"]["hypothesis"],
                "seed": 17,
                "decision_label": "PENDING_SCIENTIFIC_EVALUATION",
                "keep_allowed": False,
                "later_seed_authorized": False,
                "repeat_authorized": False,
                "next_candidate_preparation_authorized": False,
                "claim_boundary": dataset["interpretation_boundary"],
            },
        }
    )
    run["training"]["epochs"] = EPOCHS
    run["training"]["imgsz"] = 160
    run["training"]["seed"] = 17
    run["training"]["run_name"] = run_id()
    validate_run_config(config, baseline, run)
    return run


def validate_run_config(
    config: dict[str, Any], baseline: dict[str, Any], run: dict[str, Any]
) -> None:
    require(run["experiment_id"] == CANDIDATE_ID, "Unexpected scientific candidate")
    require(run["phase"] == 11, "Scientific phase changed")
    for key in ("weights", "environment", "evaluation", "final_event_seal", "protocol_id"):
        require(run[key] == baseline[key], f"Frozen setting changed: {key}")
    require(run["expected_counts"] == config["dataset"]["expected_counts"], "Population changed")
    training = run["training"]
    require(training["epochs"] == EPOCHS, "Scientific run must use 30 epochs")
    require(training["imgsz"] == 160, "R160 input size changed")
    require(training["batch"] == 16, "Batch changed")
    require(training["workers"] == 0, "Worker policy changed")
    require(training["seed"] == 17, "Scientific seed changed")
    require(training["amp"] is False, "AMP changed")
    require(training["deterministic"] is True, "Determinism changed")
    require(training["patience"] == 0, "Early stopping entered science")
    require(training["save_period"] == 1, "Checkpoint schedule changed")
    require(
        all(float(value) == 0.0 for value in training["augmentation"].values()),
        "An unregistered Ultralytics augmentation entered science",
    )
    require(run["phase11_augmentation"] == config["profile"], "Gaussian profile changed")
    require(shared.augmentation_profile(run) == config["profile"], "Shared runner rejected Gaussian")
    require(
        shared.trainer_class_for_config(run).augmentation_profile == config["profile"],
        "Trainer did not bind the Gaussian profile",
    )
    require(run["phase11_candidate"]["model_metrics_prohibited"] is False, "Scientific metrics are locked")
    require(run["phase11_candidate"]["scientific_training_authorized"] is True, "Science was disabled")
    require(run["phase11_screen"]["keep_allowed"] is False, "One seed could produce KEEP")
    require(run["phase11_screen"]["later_seed_authorized"] is False, "Another seed entered science")
    require(run["phase11_screen"]["repeat_authorized"] is False, "A repeat entered science")


def validate_only(config: dict[str, Any]) -> dict[str, Any]:
    run = build_run_config(config)
    rows, input_audit = shared.validate_inputs(run)
    environment = shared.environment_record(run)
    shared.validate_environment(run, environment)
    require(len(rows) == 3242, "Full R160 population was not selected")
    require(input_audit["counts"] == {"TRAIN": 2270, "VALIDATION": 972}, "Split changed")
    require(input_audit["final_event_audit"]["sealed_references"] == 0, "Final event entered science")
    require(input_audit["source_data_reads_from_final_event"] == 0, "Final-event source was read")
    return {
        "run_config": run,
        "rows": rows,
        "input_audit": input_audit,
        "environment": environment,
    }


def mark_preflight_ready(
    config_path: Path, config: dict[str, Any], result: dict[str, Any]
) -> None:
    config["status"] = PREFLIGHT_CONFIG_STATUS
    config["preflight"] = result
    config["next_gate"] = result["next_gate"]
    write_json(config_path, config)
    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    state["status"] = PREFLIGHT_STATE
    current = state["current_candidate"]
    current["status"] = PREFLIGHT_CONFIG_STATUS
    current["preflight"] = result
    current["next_gate"] = result["next_gate"]
    gate = state["current_advisor_preparation_gate"]
    gate["status"] = PREFLIGHT_CONFIG_STATUS
    gate["preflight"] = result
    gate["required_actions"] = [result["next_gate"]]
    review = state["current_review_gate"]
    review["status"] = "GAUSSIAN_SCIENTIFIC_PREFLIGHT_PASS_READY_FOR_MIGUEL_TERMINAL_EXECUTION"
    review["required_action"] = result["next_gate"]
    write_json(STATE_PATH, state)


def write_run_state(
    status: str,
    consumed: bool,
    completed: bool,
    result: dict[str, Any] | None = None,
) -> None:
    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    state["status"] = status
    current = state["current_candidate"]
    require(current["logical_id"] == CANDIDATE_ID, "Shared candidate changed")
    current["status"] = status.replace("ADVISOR_GAUSSIAN_", "")
    current["scientific_training_authorized"] = not consumed
    current["scientific_authorization_consumed"] = consumed
    current["scientific_training_completed"] = completed
    gate = state["current_advisor_preparation_gate"]
    gate["scientific_training_authorized"] = not consumed
    gate["scientific_authorization_consumed"] = consumed
    gate["scientific_training_completed"] = completed
    gate["status"] = status.replace("ADVISOR_", "")
    if result is not None and completed:
        current["scientific_decision"] = result["decision"]
        current["keep_allowed"] = result["keep_allowed"]
        current["scientific_result"] = result
        current["completed_scientific_seeds"] = [17]
        current["next_gate"] = result["next_gate"]
        gate["scientific_result"] = result
        gate["scientific_decision"] = result["decision"]
        gate["keep_allowed"] = result["keep_allowed"]
        gate["required_actions"] = [result["next_gate"]]
    elif result is not None:
        current["scientific_failure"] = result
        current["next_gate"] = result["next_gate"]
        gate["scientific_failure"] = result
        gate["required_actions"] = [result["next_gate"]]
    review = state["current_review_gate"]
    if completed and result is not None:
        review["status"] = "SCIENTIFIC_SEED17_COMPLETE_WAITING_MIGUEL_REVIEW"
        review["required_action"] = result["next_gate"]
        review["formal_decision"] = result["decision"]
        review["keep_allowed"] = result["keep_allowed"]
    elif consumed and result is not None:
        review["status"] = "SCIENTIFIC_ATTEMPT_FAILED_AUTHORIZATION_CONSUMED"
        review["required_action"] = result["next_gate"]
    elif consumed:
        review["status"] = "SCIENTIFIC_SEED17_IN_PROGRESS_AUTHORIZATION_CONSUMED"
        review["required_action"] = "WAIT_FOR_THE_ONE_SHOT_GAUSSIAN_SCIENTIFIC_HANDOFF"
    write_json(STATE_PATH, state)


def consume_authorization(config_path: Path, config: dict[str, Any]) -> None:
    config["scientific_training_authorized"] = False
    config["scientific_authorization_consumed"] = True
    config["status"] = "SCIENTIFIC_SEED17_IN_PROGRESS_AUTHORIZATION_CONSUMED"
    write_json(config_path, config)
    write_run_state(
        "ADVISOR_GAUSSIAN_SCIENTIFIC_SEED17_IN_PROGRESS_AUTHORIZATION_CONSUMED",
        consumed=True,
        completed=False,
    )


def complete_authorization(
    config_path: Path, config: dict[str, Any], result: dict[str, Any]
) -> None:
    config["scientific_training_authorized"] = False
    config["scientific_authorization_consumed"] = True
    config["scientific_training_completed"] = True
    config["completed_scientific_seeds"] = [17]
    config["scientific_result"] = result
    config["scientific_decision"] = result["decision"]
    config["keep_allowed"] = result["keep_allowed"]
    config["status"] = "SCIENTIFIC_SEED17_COMPLETE_WAITING_MIGUEL_REVIEW"
    config["next_gate"] = result["next_gate"]
    write_json(config_path, config)
    write_run_state(
        "ADVISOR_GAUSSIAN_SCIENTIFIC_SEED17_COMPLETE_WAITING_MIGUEL_REVIEW",
        consumed=True,
        completed=True,
        result=result,
    )


def mark_failed(config_path: Path, error: Exception) -> None:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("scientific_authorization_consumed") is not True:
        return
    if config.get("scientific_training_completed") is True:
        return
    _, _, failure_report = artifact_paths(config)
    failure = {
        "status": "FAILED_AUTHORIZATION_CONSUMED",
        "candidate_id": CANDIDATE_ID,
        "seed": 17,
        "error_type": type(error).__name__,
        "error_message": str(error),
        "rerun_authorized": False,
        "scientific_metrics_may_be_viewed": True,
        "next_gate": "RETURN_FAILURE_TO_MIGUEL_DO_NOT_RERUN",
    }
    write_json(failure_report, failure)
    config["scientific_training_authorized"] = False
    config["status"] = "SCIENTIFIC_SEED17_ATTEMPT_FAILED_AUTHORIZATION_CONSUMED"
    config["scientific_failure"] = failure
    write_json(config_path, config)
    write_run_state(
        "ADVISOR_GAUSSIAN_SCIENTIFIC_SEED17_ATTEMPT_FAILED_AUTHORIZATION_CONSUMED",
        consumed=True,
        completed=False,
        result=failure,
    )


def run_scientific(config_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    validated = validate_only(config)
    run = validated["run_config"]
    rows = validated["rows"]
    input_audit = validated["input_audit"]
    environment = validated["environment"]
    output_root, report_root, _ = artifact_paths(config)
    output_root.mkdir(parents=True, exist_ok=False)
    write_json(output_root / "authorization_snapshot.json", config["scientific_authorization"])
    write_json(output_root / "input_audit.json", input_audit)
    write_json(output_root / "resolved_scientific_config.json", run)
    write_json(output_root / "environment.json", environment)

    # Consume the one-shot permission immediately before model loading.
    consume_authorization(config_path, config)
    training = shared.run_training(run, output_root, input_audit)
    require(training["model_metrics_extracted"] is True, "Scientific metrics remained locked")
    require(training["epochs_completed"] == EPOCHS, "Scientific training did not complete 30 epochs")
    require(training["epoch_checkpoint_count"] == EPOCHS, "Scientific training lacks 30 checkpoints")
    require(training["registered_augmentation_profile"] == config["profile"], "Completed profile changed")

    summary = shared.run_evaluation(run, output_root, rows, input_audit, training)
    require(summary["status"] == "COMPLETE", "Scientific evaluation did not complete")
    require(all(summary["checks"].values()), "A scientific evaluation check failed")
    candidate_summary = summary_for_comparison(summary, shared.sanitized_summary)
    comparison = compare_to_r160(config, CANDIDATE_ID, candidate_summary)
    comparison["seed"] = 17
    comparison["profile"] = copy.deepcopy(config["profile"])
    comparison["timing_projection_training_minutes"] = config["scientific_authorization"][
        "timing_projection_training_minutes"
    ]
    comparison["frozen_split_decision"] = config["dataset"]["split_decision"]
    comparison["other_seed_authorized"] = False
    comparison["repeat_authorized"] = False
    comparison["other_candidate_authorized"] = False
    comparison["final_event"] = {
        "name": "Hurricane Laura",
        "references": 0,
        "source_reads": 0,
        "status": "SEALED",
    }
    comparison["next_gate"] = (
        "MIGUEL_REVIEWS_GAUSSIAN_SEED17_BEFORE_ANY_LATER_SEED_OR_OTHER_CANDIDATE"
    )
    write_json(output_root / comparison_filename(), comparison)
    write_json(report_root / comparison_filename(), comparison)

    result = {
        "status": "PASS",
        "candidate_id": CANDIDATE_ID,
        "transform_protocol_version": PROTOCOL_VERSION,
        "seed": 17,
        "scientific_epochs_completed": training["epochs_completed"],
        "epoch_checkpoints": training["epoch_checkpoint_count"],
        "checkpoint_threshold_pairs_evaluated": 570,
        "decision": comparison["scientific_decision"],
        "keep_allowed": False,
        "selected_epoch": comparison["selected_checkpoint"]["epoch"],
        "selected_confidence_threshold": comparison["selected_checkpoint"]["confidence_threshold"],
        "equal_source_macro_f1": comparison["equal_source_macro_f1"]["candidate"],
        "equal_source_macro_f1_delta": comparison["equal_source_macro_f1"]["delta"],
        "pooled_macro_f1": comparison["pooled_macro_f1"]["candidate"],
        "major_recall": comparison["major_recall"]["candidate"],
        "destroyed_recall": comparison["destroyed_recall"]["candidate"],
        "dangerous_false_negative_count": comparison["dangerous_false_negative_count"]["candidate"],
        "all_scientific_checks_pass": all(summary["checks"].values()),
        "scientific_authorization_consumed": True,
        "other_seed_authorized": False,
        "repeat_authorized": False,
        "other_candidate_authorized": False,
        "laura_references": 0,
        "laura_source_reads": 0,
        "summary_report": str((report_root / "summary.json").relative_to(ROOT)),
        "summary_report_sha256": sha256_file(report_root / "summary.json"),
        "comparison_report": str((report_root / comparison_filename()).relative_to(ROOT)),
        "comparison_report_sha256": sha256_file(report_root / comparison_filename()),
        "claim_boundary": config["dataset"]["interpretation_boundary"],
        "next_gate": comparison["next_gate"],
    }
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
    config = load_candidate(config_path)
    if args.stage == "validate":
        validated = validate_only(config)
        result = {
            "status": "PASS",
            "candidate_id": CANDIDATE_ID,
            "samples": validated["input_audit"]["total"],
            "train": validated["input_audit"]["counts"]["TRAIN"],
            "validation": validated["input_audit"]["counts"]["VALIDATION"],
            "epochs_started": 0,
            "model_loaded": False,
            "scientific_epochs_authorized": EPOCHS,
            "seed_authorized": 17,
            "scientific_metrics_authorized": True,
            "other_seed_authorized": False,
            "repeat_authorized": False,
            "other_candidate_authorized": False,
            "gaussian_candidate_authorized": True,
            "rot3_candidate_authorized": False,
            "flips_candidate_authorized": False,
            "laura_references": 0,
            "laura_source_reads": 0,
            "next_gate": "RUN_EXACTLY_ONCE_GAUSSIAN_SCIENTIFIC_SEED17_WITH_STAGE_ALL_AND_RETURN_HANDOFF",
        }
        mark_preflight_ready(config_path, config, result)
        print("ADVISOR_GAUSSIAN_SCIENTIFIC_PREFLIGHT_BEGIN")
        print(json.dumps(result, indent=2, sort_keys=True))
        print("ADVISOR_GAUSSIAN_SCIENTIFIC_PREFLIGHT_END")
        return
    try:
        result = run_scientific(config_path, config)
    except Exception as exc:
        mark_failed(config_path, exc)
        raise
    print("ADVISOR_GAUSSIAN_SCIENTIFIC_HANDOFF_BEGIN")
    print(json.dumps(result, indent=2, sort_keys=True))
    print("ADVISOR_GAUSSIAN_SCIENTIFIC_HANDOFF_END")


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
        print("ADVISOR_GAUSSIAN_SCIENTIFIC_FAILURE_HANDOFF_BEGIN")
        print(json.dumps(failure, indent=2, sort_keys=True))
        print("ADVISOR_GAUSSIAN_SCIENTIFIC_FAILURE_HANDOFF_END")
        raise
