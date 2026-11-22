#!/usr/bin/env python3
"""Validate or run one separately authorized metric-blind Gaussian timing epoch."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

try:
    from scripts import run_yolov8_uav_advisor_flips_timing as timing_shared
    from scripts import run_yolov8_uav_phase9_baseline as shared
    from scripts.yolov8_uav_advisor_augmentations import (
        PROTOCOL_VERSION,
        validate_profile,
    )
except ImportError:  # Support ``python scripts/...py``.
    import run_yolov8_uav_advisor_flips_timing as timing_shared
    import run_yolov8_uav_phase9_baseline as shared
    from yolov8_uav_advisor_augmentations import (
        PROTOCOL_VERSION,
        validate_profile,
    )


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/yolov8_uav_advisor_gaussian_timing.json"
BASELINE_CONFIG = ROOT / "configs/yolov8_uav_phase9_baseline.json"
STATE_PATH = ROOT / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json"
TIMING_ROOT = (
    ROOT
    / "outputs/local_context/yolov8_uav_advisor_augmentations"
    / "gaussian_timing/repeat_01"
)
SANITIZED_REPORT = ROOT / "reports/yolov8_uav/Y8-UAV-A07-GAUSSIAN-R160/timing_epoch.json"
FAILURE_REPORT = (
    ROOT
    / "reports/yolov8_uav/Y8-UAV-A07-GAUSSIAN-R160"
    / "timing_attempt_01_failure.json"
)
CANDIDATE_ID = "Y8-UAV-A07-GAUSSIAN-R160"
RUN_ID = "Y8-UAV-A07-GAUSSIAN-R160__timing__seed17"
PREPARED_STATE = "ADVISOR_GAUSSIAN_TIMING_PREPARED_AWAITING_MIGUEL_AUTHORIZATION"
AUTHORIZED_STATE = "ADVISOR_GAUSSIAN_TIMING_AUTHORIZED_NOT_STARTED"


require = timing_shared.require
project_path = timing_shared.project_path
sha256_file = timing_shared.sha256_file
write_json = timing_shared.write_json
active_branch = timing_shared.active_branch
read_epoch_seconds_without_model_metrics = timing_shared.read_epoch_seconds_without_model_metrics
timing_band = timing_shared.timing_band


def load_candidate(
    path: Path = DEFAULT_CONFIG, *, require_timing_authorization: bool = False
) -> dict[str, Any]:
    candidate = json.loads(path.read_text(encoding="utf-8"))
    require(active_branch() == "miguel/uav-preprocessing", "Wrong active Git branch")
    require(candidate["candidate_id"] == CANDIDATE_ID, "Timing candidate changed")
    require(candidate["control"] == "Y8-UAV-R160", "R160 control changed")
    require(candidate["protocol_id"] == "Y8-UAV-PROTOCOL-v1", "Protocol changed")
    require(
        candidate["transform_protocol_version"] == PROTOCOL_VERSION,
        "Advisor transform protocol changed",
    )
    require(candidate["allowed_timing_epochs"] == 1, "Timing epoch count changed")
    require(candidate["allowed_timing_seed"] == 17, "Timing seed changed")
    require(candidate["candidate_metrics_may_be_viewed"] is False, "Timing metrics unlocked")
    require(candidate["scientific_training_authorized"] is False, "Science entered timing")
    require(candidate["later_seed_authorized"] is False, "Another seed entered timing")
    require(candidate["repeat_authorized"] is False, "A repeat entered timing")
    require(
        candidate["next_candidate_preparation_authorized"] is False,
        "Another candidate entered timing",
    )
    require(candidate["external_search_authorized"] is False, "External search authorized")
    require(
        candidate["external_service_access_authorized"] is False,
        "External service access authorized",
    )
    require(candidate["final_event_access_authorized"] is False, "Final event authorized")
    require(
        candidate["rot3_disposition"]["decision"] == "NEEDS FULL DATA — INCONCLUSIVE",
        "ROT3 result was rewritten",
    )
    require(
        candidate["rot3_disposition"]["five_seed_confirmation_authorized"] is False,
        "ROT3 five-seed confirmation was authorized",
    )

    authorized = candidate["status"] == "TIMING_EPOCH_AUTHORIZED_NOT_STARTED"
    require(
        candidate["status"]
        in {
            "TIMING_EPOCH_PREPARED_AWAITING_MIGUEL_AUTHORIZATION",
            "TIMING_EPOCH_AUTHORIZED_NOT_STARTED",
        },
        "Gaussian timing status changed",
    )
    if require_timing_authorization:
        require(authorized, "Gaussian timing is not authorized")
    require(
        candidate["timing_epoch_authorized"] is authorized,
        "Gaussian timing authorization state changed",
    )
    require(candidate["timing_authorization_consumed"] is False, "Timing permission consumed")
    require(candidate["timing_epoch_completed"] is False, "Timing already complete")
    if authorized:
        authorization = candidate["timing_authorization"]
        require(isinstance(authorization, dict), "Owner timing authorization is missing")
        require(authorization["approved_by"] == "Miguel", "Owner authorization is missing")
        require(authorization["epochs"] == 1 and authorization["seed"] == 17, "Authorization changed")
        require(authorization["device"] == "cpu", "Timing device changed")
        require(authorization["input_size"] == 160, "Authorized input size changed")
        require(authorization["train_samples"] == 2270, "Authorized TRAIN count changed")
        require(authorization["validation_samples"] == 972, "Authorized VALIDATION count changed")
        require(authorization["metrics_prohibited"] is True, "Timing metrics are not prohibited")
        require(authorization["retry_authorized"] is False, "A timing retry was authorized")
        require(authorization["scientific_training_authorized"] is False, "Science was authorized")
        require(authorization["other_seed_authorized"] is False, "Another seed was authorized")
        require(authorization["other_candidate_authorized"] is False, "Another candidate was authorized")
        require(authorization["final_event_access_authorized"] is False, "Final event was authorized")
        require(
            authorization["split_rebuild_or_remap_authorized"] is False,
            "The frozen split was changed",
        )
    else:
        require(candidate["timing_authorization"] is None, "Unapproved timing details entered config")

    preparation_path = project_path(candidate["preparation_config"])
    require(preparation_path.is_file(), "Advisor preparation config is missing")
    require(
        sha256_file(preparation_path) == candidate["expected_preparation_config_sha256"],
        "Advisor preparation config changed",
    )
    preparation = json.loads(preparation_path.read_text(encoding="utf-8"))
    require(preparation["status"] == "PREPARED_NO_TRAINING", "Preparation status changed")
    require(preparation["timing_epoch_authorized"] is False, "Preparation-only scope changed")
    require(preparation["scientific_training_authorized"] is False, "Preparation unlocked science")
    require(preparation["profiles"][CANDIDATE_ID] == candidate["profile"], "Frozen Gaussian profile changed")
    require(
        preparation["split_protocol_decision"]["status"]
        == "RESOLVED_BY_MIGUEL_RETAIN_FROZEN_WITHIN_SOURCE_SPLIT",
        "Frozen split decision changed",
    )
    profile = validate_profile(candidate["profile"])
    require(profile["family"] == "a07_gaussian_noise_r160", "Gaussian family changed")
    require(profile["sigma_uint8"] == 2, "Frozen Gaussian sigma changed")

    evidence = candidate["preparation_evidence"]
    static_path = project_path(evidence["sanitized_report"])
    loader_path = project_path(evidence["sanitized_loader_report"])
    require(static_path.is_file() and loader_path.is_file(), "No-training evidence is missing")
    require(
        sha256_file(static_path) == evidence["expected_sanitized_report_sha256"],
        "Static no-training report changed",
    )
    require(
        sha256_file(loader_path) == evidence["expected_sanitized_loader_report_sha256"],
        "Loader no-training report changed",
    )
    static = json.loads(static_path.read_text(encoding="utf-8"))
    loader = json.loads(loader_path.read_text(encoding="utf-8"))
    require(static["status"] == "PASS_VISUAL_APPROVED_NO_TRAINING", "Static gate changed")
    require(loader["status"] == "PASS", "Loader gate changed")
    require(static["scope"]["timing_epochs_run"] == 0, "A prior timing epoch entered evidence")
    require(static["scope"]["scientific_epochs_run"] == 0, "A scientific epoch entered evidence")
    selection = static["noise_train_only_selection"]
    require(selection["selection_role"] == "TRAIN_ONLY", "Noise selection role changed")
    require(selection["selected_sigma_uint8"] == 2, "Noise selection changed")
    require(selection["train_images_with_estimate"] == 2270, "TRAIN noise audit changed")
    require(selection["validation_images_read_for_selection"] == 0, "VALIDATION selected sigma")
    require(selection["final_event_images_read_for_selection"] == 0, "Final event selected sigma")
    effect = static["geometry_and_alpha"]["noise_epoch0_effect"]
    require(effect["applied_samples"] > 0, "Gaussian audit changed no TRAIN RGB")
    require(effect["changed_samples"] == effect["applied_samples"], "Applied Gaussian samples did not change")
    require(static["geometry_and_alpha"]["invalid_rgb_nonblack_values"] == 0, "Invalid RGB changed")
    require(loader["checks"]["validation_bit_exact_to_r160"] is True, "VALIDATION changed")
    require(loader["checks"]["noise_targets_bit_exact"] is True, "Gaussian targets changed")
    require(
        loader["train_profiles"][CANDIDATE_ID]["status"] == "PASS",
        "Gaussian loader audit changed",
    )

    dataset = candidate["dataset"]
    require(
        sha256_file(project_path(dataset["dataset_yaml"]))
        == dataset["expected_dataset_yaml_sha256"],
        "R160 dataset YAML changed",
    )

    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    current = state["current_candidate"]
    expected_state = AUTHORIZED_STATE if authorized else PREPARED_STATE
    require(state["status"] == expected_state, "Operational Gaussian state changed")
    require(current["logical_id"] == CANDIDATE_ID, "Gaussian is not the current candidate")
    require(current["config"] == str(path.relative_to(ROOT)), "State timing config changed")
    require(current["transform_protocol_version"] == PROTOCOL_VERSION, "State profile changed")
    require(current["timing_epoch_authorized"] is authorized, "State timing authorization changed")
    require(current["timing_authorization_consumed"] is False, "State timing was consumed")
    require(current["timing_epoch_completed"] is False, "State timing is complete")
    require(current["scientific_training_authorized"] is False, "State authorizes science")
    require(current["later_seed_authorized"] is False, "State authorizes another seed")
    require(current["repeat_authorized"] is False, "State authorizes a repeat")
    require(current["final_event_access_authorized"] is False, "State authorizes final event")
    require(state["next_candidate_locked_until_current_closure"] is True, "Next candidate unlocked")
    require(state["next_candidate_locked_until_miguel_review"] is True, "Owner-review lock missing")
    return candidate


def build_timing_config(candidate: dict[str, Any]) -> dict[str, Any]:
    baseline = shared.load_config(BASELINE_CONFIG)
    run = copy.deepcopy(baseline)
    run.pop("completion", None)
    dataset = candidate["dataset"]
    run.update(
        {
            "experiment_id": CANDIDATE_ID,
            "run_id": RUN_ID,
            "phase": 11,
            "status": "TIMING_ONLY_METRICS_PROHIBITED",
            "dataset_id": dataset["dataset_id"],
            "dataset_summary": dataset["dataset_summary"],
            "materialized_manifest": dataset["materialized_manifest"],
            "dataset_yaml": dataset["dataset_yaml"],
            "expected_dataset_sha256": dataset["expected_dataset_sha256"],
            "expected_effective_assignment_sha256": dataset["expected_effective_assignment_sha256"],
            "expected_materialized_manifest_sha256": dataset["expected_materialized_manifest_sha256"],
            "expected_counts": copy.deepcopy(dataset["expected_counts"]),
            "output_root": str(TIMING_ROOT),
            "sanitized_report_root": str(SANITIZED_REPORT.parent),
            "phase11_augmentation": copy.deepcopy(candidate["profile"]),
            "phase11_candidate": {
                "purpose": "TIMING_ONLY",
                "control": "Y8-UAV-R160",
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
    run["training"]["imgsz"] = 160
    run["training"]["seed"] = 17
    run["training"]["run_name"] = RUN_ID
    validate_timing_config(candidate, baseline, run)
    return run


def validate_timing_config(
    candidate: dict[str, Any], baseline: dict[str, Any], run: dict[str, Any]
) -> None:
    require(run["experiment_id"] == CANDIDATE_ID, "Unexpected timing candidate")
    require(run["phase"] == 11, "Timing phase changed")
    for key in ("weights", "environment", "evaluation", "final_event_seal", "protocol_id"):
        require(run[key] == baseline[key], f"Frozen setting changed: {key}")
    require(run["expected_counts"] == candidate["dataset"]["expected_counts"], "Population changed")
    training = run["training"]
    require(training["epochs"] == 1, "Timing must run exactly one epoch")
    require(training["imgsz"] == 160, "R160 input size changed")
    require(training["batch"] == 16, "Batch changed")
    require(training["seed"] == 17, "Timing seed changed")
    require(training["workers"] == 0, "Worker policy changed")
    require(training["amp"] is False, "AMP changed")
    require(training["deterministic"] is True, "Determinism changed")
    require(training["patience"] == 0, "Early stopping entered timing")
    require(training["save_period"] == 1, "Checkpoint policy changed")
    require(
        all(float(value) == 0.0 for value in training["augmentation"].values()),
        "An unregistered Ultralytics augmentation entered timing",
    )
    require(run["phase11_augmentation"] == candidate["profile"], "Gaussian profile changed")
    require(shared.augmentation_profile(run) == candidate["profile"], "Shared runner rejected Gaussian")
    require(
        shared.trainer_class_for_config(run).augmentation_profile == candidate["profile"],
        "Trainer did not bind the Gaussian profile",
    )
    require(run["phase11_candidate"]["model_metrics_prohibited"] is True, "Metrics unlocked")
    require(
        run["phase11_candidate"]["scientific_training_authorized"] is False,
        "Scientific training unlocked",
    )


def validate_only(candidate: dict[str, Any]) -> dict[str, Any]:
    run = build_timing_config(candidate)
    rows, input_audit = shared.validate_inputs(run)
    environment = shared.environment_record(run)
    shared.validate_environment(run, environment)
    require(len(rows) == 3242, "Full R160 population was not selected")
    require(input_audit["counts"] == {"TRAIN": 2270, "VALIDATION": 972}, "Split changed")
    require(input_audit["final_event_audit"]["sealed_references"] == 0, "Final event entered timing")
    require(input_audit["source_data_reads_from_final_event"] == 0, "Final-event source was read")
    return {"run_config": run, "input_audit": input_audit, "environment": environment}


def update_authorization_state(
    config_path: Path,
    candidate: dict[str, Any],
    status: str,
    completed: bool,
    timing_result: dict[str, Any] | None = None,
) -> None:
    candidate["timing_authorization_consumed"] = True
    candidate["timing_epoch_authorized"] = False
    candidate["timing_epoch_completed"] = completed
    candidate["status"] = status
    if timing_result is not None:
        candidate["timing_result"] = timing_result
        candidate["next_gate"] = timing_result["next_gate"]
    write_json(config_path, candidate)

    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    current = state["current_candidate"]
    current["timing_authorization_consumed"] = True
    current["timing_epoch_authorized"] = False
    current["timing_epoch_completed"] = completed
    current["status"] = status
    if timing_result is not None:
        current["timing_result"] = timing_result
        current["next_gate"] = timing_result["next_gate"]
    state["status"] = f"ADVISOR_GAUSSIAN_{status}"
    gate = state["current_advisor_preparation_gate"]
    gate["status"] = status
    gate["timing_authorization_consumed"] = True
    gate["timing_epoch_authorized"] = False
    gate["timing_epoch_completed"] = completed
    if timing_result is not None:
        gate["timing_result"] = timing_result
        gate["required_actions"] = [timing_result["next_gate"]]
        review_gate = state["current_review_gate"]
        review_gate["status"] = "TIMING_COMPLETE_WAITING_SCIENTIFIC_AUTHORIZATION"
        review_gate["required_action"] = timing_result["next_gate"]
    write_json(STATE_PATH, state)


def run_timing(config_path: Path, candidate: dict[str, Any]) -> dict[str, Any]:
    require(not SANITIZED_REPORT.exists(), f"Refusing to overwrite timing report: {SANITIZED_REPORT}")
    require(not FAILURE_REPORT.exists(), f"A prior timing attempt already exists: {FAILURE_REPORT}")
    require(not TIMING_ROOT.exists(), f"Refusing to overwrite or repeat timing: {TIMING_ROOT}")

    validated = validate_only(candidate)
    run = validated["run_config"]
    input_audit = validated["input_audit"]
    environment = validated["environment"]
    TIMING_ROOT.mkdir(parents=True, exist_ok=False)
    write_json(
        TIMING_ROOT / "authorization_snapshot.json",
        {
            **candidate["timing_authorization"],
            "candidate_id": CANDIDATE_ID,
            "scientific_metrics_may_be_read": False,
        },
    )
    write_json(TIMING_ROOT / "input_audit.json", input_audit)
    write_json(TIMING_ROOT / "resolved_timing_config.json", run)
    write_json(TIMING_ROOT / "environment.json", environment)

    update_authorization_state(config_path, candidate, "TIMING_ATTEMPT_IN_PROGRESS", False)
    training = shared.run_training(run, TIMING_ROOT, input_audit)
    require(training["model_metrics_extracted"] is False, "Shared runner extracted prohibited metrics")
    epoch_seconds = read_epoch_seconds_without_model_metrics(Path(training["results_csv"]))
    projected_minutes = epoch_seconds * 30.0 / 60.0
    band = timing_band(projected_minutes, candidate)
    next_gate = (
        "HARD_STOP_DO_NOT_AUTHORIZE_GAUSSIAN_SCIENTIFIC_RUN"
        if band == "HARD_STOP_ABOVE_FOUR_HOURS"
        else "MIGUEL_REVIEWS_TIME_AND_SEPARATELY_AUTHORIZES_OR_REJECTS_THE_30_EPOCH_SEED17_GAUSSIAN_SCIENTIFIC_RUN"
    )
    timing_result = {
        "status": "PASS",
        "report": str(SANITIZED_REPORT.relative_to(ROOT)),
        "complete_timing_epochs": 1,
        "measured_epoch_seconds": epoch_seconds,
        "observed_total_wall_seconds": training["timing"]["total_wall_seconds"],
        "projected_30_epoch_minutes": projected_minutes,
        "time_band": band,
        "metrics_extracted_or_interpreted": False,
        "scientific_training_completed": False,
        "other_seed_run": False,
        "other_candidate_run": False,
        "laura_references": 0,
        "laura_source_reads": 0,
        "next_gate": next_gate,
    }
    result = {
        "status": "PASS",
        "candidate_id": CANDIDATE_ID,
        "transform_protocol_version": PROTOCOL_VERSION,
        "control": "Y8-UAV-R160",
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
        "preparation_config_sha256": candidate["expected_preparation_config_sha256"],
        "static_report_sha256": candidate["preparation_evidence"]["expected_sanitized_report_sha256"],
        "loader_report_sha256": candidate["preparation_evidence"]["expected_sanitized_loader_report_sha256"],
        "split_interpretation_boundary": candidate["dataset"]["interpretation_boundary"],
        "checks": {
            "same_initial_weights": True,
            "same_seed_17": True,
            "same_full_population": input_audit["total"] == 3242,
            "same_frozen_train_validation_roles": input_audit["counts"]
            == {"TRAIN": 2270, "VALIDATION": 972},
            "one_epoch_only": training["epochs_completed"] == 1,
            "one_epoch_checkpoint_written": training["epoch_checkpoint_count"] == 1,
            "registered_gaussian_profile_used": training["registered_augmentation_profile"]
            == candidate["profile"],
            "validation_augmentation_none": candidate["profile"]["validation_augmentation"]
            == "none",
            "model_metrics_not_extracted": training["model_metrics_extracted"] is False,
            "metrics_not_used_for_selection": True,
            "zero_final_event_references": input_audit["final_event_audit"]["sealed_references"]
            == 0,
            "zero_final_event_source_reads": input_audit["source_data_reads_from_final_event"]
            == 0,
            "scientific_training_not_run": True,
            "other_seed_not_run": True,
            "other_candidate_not_run": True,
            "split_not_rebuilt_or_remapped": True,
        },
        "next_gate": next_gate,
    }
    require(all(result["checks"].values()), "A Gaussian timing safety check failed")
    write_json(TIMING_ROOT / "result.json", {**result, "training_completion": training})
    write_json(SANITIZED_REPORT, result)
    timing_result["report_sha256"] = sha256_file(SANITIZED_REPORT)
    update_authorization_state(
        config_path,
        candidate,
        "TIMING_EPOCH_COMPLETE_WAITING_MIGUEL_TIME_REVIEW",
        True,
        timing_result,
    )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--stage", choices=("validate", "timing"), default="validate")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    candidate = load_candidate(
        config_path, require_timing_authorization=args.stage == "timing"
    )
    if args.stage == "validate":
        validated = validate_only(candidate)
        print(
            json.dumps(
                {
                    "status": "PASS",
                    "candidate_id": CANDIDATE_ID,
                    "samples": validated["input_audit"]["total"],
                    "train": validated["input_audit"]["counts"]["TRAIN"],
                    "validation": validated["input_audit"]["counts"]["VALIDATION"],
                    "seed": 17,
                    "epochs_started": 0,
                    "model_loaded": False,
                    "metrics_prohibited": True,
                    "timing_epoch_authorized": candidate["timing_epoch_authorized"],
                    "scientific_training_authorized": False,
                    "other_seed_authorized": False,
                    "other_candidate_authorized": False,
                    "laura_references": 0,
                    "laura_source_reads": 0,
                    "next_gate": candidate["next_gate"],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return
    result = run_timing(config_path, candidate)
    print("ADVISOR_GAUSSIAN_TIMING_HANDOFF_BEGIN")
    print(
        json.dumps(
            {
                "status": result["status"],
                "candidate_id": CANDIDATE_ID,
                "complete_timing_epochs": 1,
                "measured_epoch_seconds": result[
                    "measured_epoch_seconds_including_validation_and_checkpoint"
                ],
                "observed_total_wall_seconds": result["observed_one_epoch_total_wall_seconds"],
                "projected_30_epoch_minutes": result["projected_30_epoch_minutes"],
                "time_band": result["time_band"],
                "metrics_extracted_or_interpreted": False,
                "scientific_training_completed": False,
                "other_seed_run": False,
                "other_candidate_run": False,
                "laura_references": 0,
                "laura_source_reads": 0,
                "report": str(SANITIZED_REPORT.relative_to(ROOT)),
                "report_sha256": sha256_file(SANITIZED_REPORT),
                "next_gate": result["next_gate"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    print("ADVISOR_GAUSSIAN_TIMING_HANDOFF_END")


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
                    DEFAULT_CONFIG,
                    candidate,
                    "TIMING_ATTEMPT_FAILED_AUTHORIZATION_CONSUMED",
                    False,
                )
        except Exception:
            pass
        print("ADVISOR_GAUSSIAN_TIMING_FAILURE_HANDOFF_BEGIN")
        print(json.dumps(failure, indent=2, sort_keys=True))
        print("ADVISOR_GAUSSIAN_TIMING_FAILURE_HANDOFF_END")
        raise
