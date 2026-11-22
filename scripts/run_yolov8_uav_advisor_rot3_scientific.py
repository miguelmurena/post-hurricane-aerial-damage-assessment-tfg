#!/usr/bin/env python3
"""Run one separately authorized 30-epoch advisor ROT3 experiment."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

try:
    from scripts import run_yolov8_uav_phase9_baseline as shared
    from scripts.run_yolov8_uav_overnight_r160 import (
        compare_to_r160,
        summary_for_comparison,
    )
    from scripts.yolov8_uav_advisor_augmentations import (
        PROTOCOL_VERSION,
        validate_profile,
    )
except ImportError:  # Support ``python scripts/...py``.
    import run_yolov8_uav_phase9_baseline as shared
    from run_yolov8_uav_overnight_r160 import (
        compare_to_r160,
        summary_for_comparison,
    )
    from yolov8_uav_advisor_augmentations import (
        PROTOCOL_VERSION,
        validate_profile,
    )


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/yolov8_uav_advisor_rot3_scientific.json"
BASELINE_CONFIG = ROOT / "configs/yolov8_uav_phase9_baseline.json"
STATE_PATH = ROOT / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json"
CANDIDATE_ID = "Y8-UAV-A01-ROT3-R160"
EPOCHS = 30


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


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def active_branch() -> str:
    completed = subprocess.run(
        ["git", "branch", "--show-current"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def scientific_seed(config: dict[str, Any]) -> int:
    return int(config["allowed_scientific_seed"])


def run_id(config: dict[str, Any]) -> str:
    return f"{CANDIDATE_ID}__rot3__seed{scientific_seed(config)}"


def comparison_filename(config: dict[str, Any]) -> str:
    return f"comparison_to_r160_seed{scientific_seed(config)}.json"


def authorized_state(config: dict[str, Any]) -> str:
    seed = scientific_seed(config)
    if seed == 17:
        return "ADVISOR_ROT3_SCIENTIFIC_PREFLIGHT_PASS_READY_FOR_MIGUEL_TERMINAL_EXECUTION"
    return f"ADVISOR_ROT3_SCIENTIFIC_SEED{seed}_AUTHORIZED_NOT_STARTED"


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
        "ROT3 scientific output already exists; repetition is not authorized",
    )
    require(
        not (report_root / "summary.json").exists(),
        "ROT3 scientific summary already exists",
    )
    require(
        not (report_root / comparison_filename(config)).exists(),
        "ROT3 R160 scientific comparison already exists",
    )
    require(
        not failure_report.exists(),
        "A prior ROT3 scientific attempt already consumed authorization",
    )


def validate_evidence(config: dict[str, Any]) -> None:
    seed = scientific_seed(config)
    timing_config_path = project_path(config["timing_config"])
    timing_report_path = project_path(config["timing_report"])
    require(timing_config_path.is_file(), "Completed ROT3 timing config is missing")
    require(timing_report_path.is_file(), "Completed ROT3 timing report is missing")
    require(
        sha256_file(timing_config_path) == config["expected_timing_config_sha256"],
        "Completed ROT3 timing config changed",
    )
    require(
        sha256_file(timing_report_path) == config["expected_timing_report_sha256"],
        "Completed ROT3 timing report changed",
    )
    timing_config = json.loads(timing_config_path.read_text(encoding="utf-8"))
    timing_report = json.loads(timing_report_path.read_text(encoding="utf-8"))
    require(
        timing_config["status"] == "TIMING_EPOCH_COMPLETE_WAITING_MIGUEL_TIME_REVIEW",
        "ROT3 timing config is not complete",
    )
    require(timing_config["timing_authorization_consumed"] is True, "Timing authorization changed")
    require(timing_config["timing_epoch_completed"] is True, "Timing epoch is not complete")
    require(timing_config["scientific_training_authorized"] is False, "Timing config unlocked science")
    timing_profile = timing_config["profile"]
    candidate_profile = config["profile"]
    require(
        {key: value for key, value in timing_profile.items() if key != "seed"}
        == {key: value for key, value in candidate_profile.items() if key != "seed"},
        "Transform profile changed after timing",
    )
    require(timing_report["status"] == "PASS", "ROT3 timing did not pass")
    require(timing_report["complete_timing_epochs"] == 1, "Timing epoch count changed")
    require(timing_report["seed"] == 17, "Registered timing seed changed")
    require(timing_report["train_samples"] == 2270, "Timing TRAIN count changed")
    require(timing_report["validation_samples"] == 972, "Timing VALIDATION count changed")
    require(
        timing_report["projected_30_epoch_minutes"] == 48.87145,
        "Timing projection changed",
    )
    require(timing_report["metrics_extracted_to_timing_report"] is False, "Timing metrics were extracted")
    require(timing_report["metrics_interpreted"] is False, "Timing metrics were interpreted")
    require(all(timing_report["checks"].values()), "A timing safety check failed")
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
    require(control_path.is_file(), f"Frozen R160 seed-{seed} control summary is missing")
    require(
        sha256_file(control_path) == control["expected_summary_sha256"],
        f"Frozen R160 seed-{seed} control summary changed",
    )
    control_summary = json.loads(control_path.read_text(encoding="utf-8"))
    require(control_summary["status"] == "COMPLETE", "R160 control is incomplete")
    require(control_summary["experiment_id"] == "Y8-UAV-R160", "R160 control ID changed")
    require(control_summary["training"]["seed"] == seed, "R160 control seed changed")

    for evidence in config.get("required_prior_scientific_evidence", []):
        evidence_path = project_path(evidence["path"])
        require(evidence_path.is_file(), f"Prior ROT3 evidence is missing: {evidence['path']}")
        require(
            sha256_file(evidence_path) == evidence["sha256"],
            f"Prior ROT3 evidence changed: {evidence['path']}",
        )

    gate_source = project_path(config["decision_gates"]["source"])
    require(gate_source.is_file(), "Frozen decision-gate evidence is missing")
    require(
        sha256_file(gate_source) == config["decision_gates"]["expected_source_sha256"],
        "Frozen decision-gate evidence changed",
    )


def load_candidate(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    seed = scientific_seed(config)
    require(active_branch() == "miguel/uav-preprocessing", "Wrong active Git branch")
    require(config["candidate_id"] == CANDIDATE_ID, "Scientific candidate changed")
    require(config["control"]["experiment_id"] == "Y8-UAV-R160", "R160 control changed")
    require(config["protocol_id"] == "Y8-UAV-PROTOCOL-v1", "Protocol changed")
    require(config["transform_protocol_version"] == PROTOCOL_VERSION, "Transform protocol changed")
    require(
        config["status"] == f"SCIENTIFIC_RUN_SEED{seed}_AUTHORIZED_NOT_STARTED",
        "ROT3 scientific status changed",
    )
    require(config["scientific_training_authorized"] is True, "Scientific run is not authorized")
    require(config["scientific_authorization_consumed"] is False, "Scientific authorization was consumed")
    require(config["scientific_training_completed"] is False, "Scientific run is already complete")
    require(config["allowed_scientific_epochs"] == EPOCHS, "Scientific epoch count changed")
    require(seed == 17, "Only the separately authorized ROT3 seed 17 is allowed")
    require(config["scientific_candidate_metrics_may_be_viewed"] is True, "Scientific metrics are locked")
    require(config["timing_candidate_metrics_may_be_viewed"] is False, "Timing metrics were unlocked")
    require(
        config["later_seed_authorized"] is False,
        "Later-seed authorization scope changed",
    )
    require(config["repeat_authorized"] is False, "A repetition entered scope")
    require(config["next_candidate_preparation_authorized"] is False, "Another candidate entered scope")
    require(config["external_search_authorized"] is False, "External search entered scope")
    require(config["external_service_access_authorized"] is False, "External service entered scope")
    require(config["final_event_access_authorized"] is False, "Final event entered scope")

    authorization = config["scientific_authorization"]
    require(authorization["approved_by"] == "Miguel", "Scientific approver changed")
    require(authorization["approval_date"] == "2026-08-23", "Scientific approval date changed")
    require(authorization["epochs"] == EPOCHS and authorization["seed"] == seed, "Authorization changed")
    require(authorization["device"] == "cpu", "Scientific device changed")
    require(authorization["input_size"] == 160, "Scientific input size changed")
    require(authorization["batch"] == 16, "Scientific batch changed")
    require(authorization["train_samples"] == 2270, "Authorized TRAIN count changed")
    require(authorization["validation_samples"] == 972, "Authorized VALIDATION count changed")
    require(authorization["control"] == "Y8-UAV-R160", "Authorized control changed")
    require(authorization["scientific_metrics_may_be_viewed"] is True, "Scientific metrics not authorized")
    require(authorization["all_30_checkpoints_evaluated"] is True, "Evaluation scope changed")
    require(authorization["checkpoint_threshold_pairs"] == 570, "Threshold evaluation scope changed")
    require(authorization["one_seed_keep_allowed"] is False, "One seed could produce KEEP")
    require(authorization["retry_authorized"] is False, "A retry was authorized")
    require(authorization["other_seed_authorized"] is False, "Another seed was authorized")
    require(authorization["other_candidate_authorized"] is False, "Another candidate was authorized")
    require(authorization["rot3_candidate_authorized"] is True, "ROT3 authorization changed")
    require(authorization["flips_candidate_authorized"] is False, "Flips entered scope")
    require(authorization["gaussian_candidate_authorized"] is False, "Gaussian noise entered scope")
    require(authorization["final_event_access_authorized"] is False, "Final event was authorized")
    require(authorization["split_rebuild_or_remap_authorized"] is False, "Frozen split changed")
    if seed == 29:
        require(authorization["seed_43_authorized"] is False, "Seed 43 entered scope")
        require(config["completed_scientific_seeds"] == [17], "Seed-29 prerequisite changed")
    if seed == 43:
        require(authorization["seed_43_authorized"] is True, "Seed 43 is not authorized")
        require(config["completed_scientific_seeds"] == [17, 29], "Seed-43 prerequisite changed")
    require(config["decision_gates"]["one_seed_keep_allowed"] is False, "One seed could KEEP")
    validate_profile(config["profile"])
    require(config["profile"]["seed"] == seed, "Transform seed changed")
    validate_evidence(config)

    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    current = state["current_candidate"]
    require(state["status"] == authorized_state(config), "Operational scientific state changed")
    require(current["logical_id"] == CANDIDATE_ID, "ROT3 is not the current candidate")
    require(current["config"] == str(path.relative_to(ROOT)), "State scientific config changed")
    require(current["scientific_training_authorized"] is True, "State does not authorize science")
    require(current["scientific_authorization_consumed"] is False, "State authorization was consumed")
    require(current["scientific_training_completed"] is False, "State says science is complete")
    require(current["allowed_scientific_epochs"] == EPOCHS, "State epoch count changed")
    require(current["allowed_scientific_seed"] == seed, "State seed changed")
    require(current["scientific_candidate_metrics_may_be_viewed"] is True, "State metrics are locked")
    require(
        current["later_seed_authorized"] is False,
        "State later-seed authorization changed",
    )
    require(current["repeat_authorized"] is False, "State authorized repetition")
    require(current["final_event_access_authorized"] is False, "State authorized final event")
    require(current["next_candidate_preparation_authorized"] is False, "State authorized another candidate")
    if seed == 29:
        later = current["later_seed_authorization"]
        require(later["seed_29"]["authorized"] is True, "State does not authorize seed 29")
        require(
            later["seed_29"]["authorization_consumed"] is False,
            "State seed-29 authorization was consumed",
        )
        require(later["seed_29"]["completed"] is False, "State says seed 29 is complete")
        require(later["seed_43"]["authorized"] is False, "State authorized seed 43")
        require(current["completed_scientific_seeds"] == [17], "State seed order changed")
    if seed == 43:
        later = current["later_seed_authorization"]
        require(later["seed_29"]["authorized"] is True, "State lost seed-29 authorization")
        require(later["seed_29"]["authorization_consumed"] is True, "Seed 29 is not consumed")
        require(later["seed_29"]["completed"] is True, "Seed 29 is not complete")
        require(later["seed_43"]["authorized"] is True, "State does not authorize seed 43")
        require(
            later["seed_43"]["authorization_consumed"] is False,
            "State seed-43 authorization was consumed",
        )
        require(later["seed_43"]["completed"] is False, "State says seed 43 is complete")
        require(
            later["seed_43"]["blocked_until_seed_29_review"] is False,
            "State still blocks seed 43",
        )
        require(current["completed_scientific_seeds"] == [17, 29], "State seed order changed")
    require(state["next_candidate_locked_until_current_closure"] is True, "Next candidate is unlocked")
    require(state["next_candidate_locked_until_miguel_review"] is True, "Owner review lock is missing")
    validate_existing_output_state(config)
    return config


def build_run_config(config: dict[str, Any]) -> dict[str, Any]:
    seed = scientific_seed(config)
    identifier = run_id(config)
    baseline = shared.load_config(BASELINE_CONFIG)
    run = copy.deepcopy(baseline)
    run.pop("completion", None)
    dataset = config["dataset"]
    output_root, report_root, _ = artifact_paths(config)
    run.update(
        {
            "experiment_id": CANDIDATE_ID,
            "run_id": identifier,
            "phase": 11,
            "status": f"SCIENTIFIC_RUN_SEED{seed}_IN_PROGRESS",
            "dataset_id": dataset["dataset_id"],
            "dataset_summary": dataset["dataset_summary"],
            "materialized_manifest": dataset["materialized_manifest"],
            "dataset_yaml": dataset["dataset_yaml"],
            "expected_dataset_sha256": dataset["expected_dataset_sha256"],
            "expected_effective_assignment_sha256": dataset[
                "expected_effective_assignment_sha256"
            ],
            "expected_materialized_manifest_sha256": dataset[
                "expected_materialized_manifest_sha256"
            ],
            "expected_counts": copy.deepcopy(dataset["expected_counts"]),
            "output_root": str(output_root),
            "sanitized_report_root": str(report_root),
            "phase11_augmentation": copy.deepcopy(config["profile"]),
            "phase11_candidate": {
                "purpose": f"SCIENTIFIC_SEED{seed}",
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
                "family": "UAV-A01",
                "control": "Y8-UAV-R160",
                "changed_variable": "fit-inside TRAIN-only rotation, probability 0.5 and continuous uniform angle from -3 to +3 degrees",
                "hypothesis": config["profile"]["hypothesis"],
                "seed": seed,
                "decision_label": "PENDING_SCIENTIFIC_EVALUATION",
                "keep_allowed": False,
                "later_seed_authorized": False,
                "repeat_authorized": False,
                "next_candidate_preparation_authorized": False,
                "claim_boundary": config["dataset"]["interpretation_boundary"],
            },
        }
    )
    run["training"]["epochs"] = EPOCHS
    run["training"]["imgsz"] = 160
    run["training"]["seed"] = seed
    run["training"]["run_name"] = identifier
    validate_run_config(config, baseline, run)
    return run


def validate_run_config(
    config: dict[str, Any], baseline: dict[str, Any], run: dict[str, Any]
) -> None:
    seed = scientific_seed(config)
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
    require(training["seed"] == seed, "Scientific seed changed")
    require(training["amp"] is False, "AMP changed")
    require(training["deterministic"] is True, "Determinism changed")
    require(training["patience"] == 0, "Early stopping entered science")
    require(training["save_period"] == 1, "Checkpoint schedule changed")
    require(
        all(float(value) == 0.0 for value in training["augmentation"].values()),
        "An unregistered Ultralytics augmentation entered science",
    )
    require(run["phase11_augmentation"] == config["profile"], "ROT3 profile changed")
    require(shared.augmentation_profile(run) == config["profile"], "Shared runner rejected ROT3")
    require(
        shared.trainer_class_for_config(run).augmentation_profile == config["profile"],
        "Trainer did not bind the ROT3 profile",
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


def write_state(
    status: str,
    consumed: bool,
    completed: bool,
    result: dict[str, Any] | None = None,
) -> None:
    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    current = state["current_candidate"]
    seed = int(current["allowed_scientific_seed"])
    require(current["logical_id"] == CANDIDATE_ID, "Shared candidate changed")
    state["status"] = status
    current["scientific_training_authorized"] = False if consumed else True
    current["scientific_authorization_consumed"] = consumed
    current["scientific_training_completed"] = completed
    gate = state["current_advisor_preparation_gate"]
    gate["scientific_training_authorized"] = False if consumed else True
    gate["scientific_authorization_consumed"] = consumed
    gate["scientific_training_completed"] = completed
    gate["status"] = status.replace("ADVISOR_", "")
    if seed in (29, 43):
        seed_key = f"seed_{seed}"
        current["later_seed_authorization"][seed_key]["authorization_consumed"] = consumed
        current["later_seed_authorization"][seed_key]["completed"] = completed
        gate["later_seed_authorization"][seed_key]["authorization_consumed"] = consumed
        gate["later_seed_authorization"][seed_key]["completed"] = completed
    if result is not None and completed:
        current["scientific_decision"] = result["decision"]
        current["keep_allowed"] = result["keep_allowed"]
        current["scientific_result"] = result
        current.setdefault("scientific_results_by_seed", {})[str(result["seed"])] = result
        current["completed_scientific_seeds"] = sorted(
            set(current.get("completed_scientific_seeds", []) + [int(result["seed"])])
        )
        current["next_gate"] = result["next_gate"]
        gate["scientific_result"] = result
        gate["scientific_decision"] = result["decision"]
        gate["keep_allowed"] = result["keep_allowed"]
        gate.setdefault("scientific_results_by_seed", {})[str(result["seed"])] = result
        gate["required_actions"] = [result["next_gate"]]
    elif result is not None:
        current["scientific_failure"] = result
        current["next_gate"] = result["next_gate"]
        gate["scientific_failure"] = result
        gate["required_actions"] = [result["next_gate"]]
    review_gate = state["current_review_gate"]
    if completed and result is not None:
        review_gate["status"] = "SCIENTIFIC_SEED17_COMPLETE_WAITING_MIGUEL_REVIEW"
        review_gate["required_action"] = result["next_gate"]
        review_gate["formal_decision"] = result["decision"]
        review_gate["keep_allowed"] = result["keep_allowed"]
    elif consumed and result is not None:
        review_gate["status"] = "SCIENTIFIC_ATTEMPT_FAILED_AUTHORIZATION_CONSUMED"
        review_gate["required_action"] = result["next_gate"]
    elif consumed:
        review_gate["status"] = "SCIENTIFIC_SEED17_IN_PROGRESS_AUTHORIZATION_CONSUMED"
        review_gate["required_action"] = "WAIT_FOR_THE_ONE_SHOT_ROT3_SCIENTIFIC_HANDOFF"
    write_json(STATE_PATH, state)


def consume_authorization(config_path: Path, config: dict[str, Any]) -> None:
    seed = scientific_seed(config)
    config["scientific_training_authorized"] = False
    config["scientific_authorization_consumed"] = True
    config["status"] = f"SCIENTIFIC_SEED{seed}_IN_PROGRESS_AUTHORIZATION_CONSUMED"
    write_json(config_path, config)
    write_state(
        f"ADVISOR_ROT3_SCIENTIFIC_SEED{seed}_IN_PROGRESS_AUTHORIZATION_CONSUMED",
        consumed=True,
        completed=False,
    )


def complete_authorization(
    config_path: Path,
    config: dict[str, Any],
    result: dict[str, Any],
) -> None:
    seed = scientific_seed(config)
    config["scientific_training_authorized"] = False
    config["scientific_authorization_consumed"] = True
    config["scientific_training_completed"] = True
    config["completed_scientific_seeds"] = sorted(
        set(config.get("completed_scientific_seeds", []) + [seed])
    )
    config["scientific_result"] = result
    config["scientific_decision"] = result["decision"]
    config["keep_allowed"] = result["keep_allowed"]
    config["status"] = f"SCIENTIFIC_SEED{seed}_COMPLETE_WAITING_MIGUEL_REVIEW"
    config["next_gate"] = result["next_gate"]
    write_json(config_path, config)
    write_state(
        f"ADVISOR_ROT3_SCIENTIFIC_SEED{seed}_COMPLETE_WAITING_MIGUEL_REVIEW",
        consumed=True,
        completed=True,
        result=result,
    )


def mark_failed(config_path: Path, error: Exception) -> None:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    seed = scientific_seed(config)
    if config.get("scientific_authorization_consumed") is not True:
        return
    if config.get("scientific_training_completed") is True:
        return
    _, _, failure_report = artifact_paths(config)
    failure = {
        "status": "FAILED_AUTHORIZATION_CONSUMED",
        "candidate_id": CANDIDATE_ID,
        "seed": seed,
        "error_type": type(error).__name__,
        "error_message": str(error),
        "rerun_authorized": False,
        "scientific_metrics_may_be_viewed": True,
        "next_gate": "RETURN_FAILURE_TO_MIGUEL_DO_NOT_RERUN",
    }
    write_json(failure_report, failure)
    config["scientific_training_authorized"] = False
    config["status"] = f"SCIENTIFIC_SEED{seed}_ATTEMPT_FAILED_AUTHORIZATION_CONSUMED"
    config["scientific_failure"] = failure
    write_json(config_path, config)
    write_state(
        f"ADVISOR_ROT3_SCIENTIFIC_SEED{seed}_ATTEMPT_FAILED_AUTHORIZATION_CONSUMED",
        consumed=True,
        completed=False,
        result=failure,
    )


def run_scientific(config_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    seed = scientific_seed(config)
    comparison_name = comparison_filename(config)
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

    # Consume the one-shot scientific permission immediately before model loading.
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
    comparison["seed"] = seed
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
        f"MIGUEL_REVIEWS_ROT3_SEED{seed}_BEFORE_ANY_LATER_SEED_OR_OTHER_CANDIDATE"
    )
    write_json(output_root / comparison_name, comparison)
    write_json(report_root / comparison_name, comparison)

    result = {
        "status": "PASS",
        "candidate_id": CANDIDATE_ID,
        "transform_protocol_version": PROTOCOL_VERSION,
        "seed": seed,
        "scientific_epochs_completed": training["epochs_completed"],
        "epoch_checkpoints": training["epoch_checkpoint_count"],
        "checkpoint_threshold_pairs_evaluated": 570,
        "decision": comparison["scientific_decision"],
        "keep_allowed": False,
        "selected_epoch": comparison["selected_checkpoint"]["epoch"],
        "selected_confidence_threshold": comparison["selected_checkpoint"][
            "confidence_threshold"
        ],
        "equal_source_macro_f1": comparison["equal_source_macro_f1"]["candidate"],
        "equal_source_macro_f1_delta": comparison["equal_source_macro_f1"]["delta"],
        "pooled_macro_f1": comparison["pooled_macro_f1"]["candidate"],
        "major_recall": comparison["major_recall"]["candidate"],
        "destroyed_recall": comparison["destroyed_recall"]["candidate"],
        "dangerous_false_negative_count": comparison[
            "dangerous_false_negative_count"
        ]["candidate"],
        "all_scientific_checks_pass": all(summary["checks"].values()),
        "scientific_authorization_consumed": True,
        "other_seed_authorized": False,
        "repeat_authorized": False,
        "other_candidate_authorized": False,
        "laura_references": 0,
        "laura_source_reads": 0,
        "summary_report": str((report_root / "summary.json").relative_to(ROOT)),
        "summary_report_sha256": sha256_file(report_root / "summary.json"),
        "comparison_report": str(
            (report_root / comparison_name).relative_to(ROOT)
        ),
        "comparison_report_sha256": sha256_file(
            report_root / comparison_name
        ),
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
        seed = scientific_seed(config)
        result = {
            "status": "PASS",
            "candidate_id": CANDIDATE_ID,
            "samples": validated["input_audit"]["total"],
            "train": validated["input_audit"]["counts"]["TRAIN"],
            "validation": validated["input_audit"]["counts"]["VALIDATION"],
            "epochs_started": 0,
            "model_loaded": False,
            "scientific_epochs_authorized": EPOCHS,
            "seed_authorized": seed,
            "scientific_metrics_authorized": True,
            "other_seed_authorized": False,
            "repeat_authorized": False,
            "other_candidate_authorized": False,
            "rot3_candidate_authorized": True,
            "flips_candidate_authorized": False,
            "gaussian_candidate_authorized": False,
            "laura_references": 0,
            "laura_source_reads": 0,
            "next_gate": "RUN_EXACTLY_ONCE_ROT3_SCIENTIFIC_SEED17_WITH_STAGE_ALL_AND_RETURN_HANDOFF",
        }
        print("ADVISOR_ROT3_SCIENTIFIC_PREFLIGHT_BEGIN")
        print(json.dumps(result, indent=2, sort_keys=True))
        print("ADVISOR_ROT3_SCIENTIFIC_PREFLIGHT_END")
        return
    try:
        result = run_scientific(config_path, config)
    except Exception as exc:
        mark_failed(config_path, exc)
        raise
    print("ADVISOR_ROT3_SCIENTIFIC_HANDOFF_BEGIN")
    print(json.dumps(result, indent=2, sort_keys=True))
    print("ADVISOR_ROT3_SCIENTIFIC_HANDOFF_END")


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
        print("ADVISOR_ROT3_SCIENTIFIC_FAILURE_HANDOFF_BEGIN")
        print(json.dumps(failure, indent=2, sort_keys=True))
        print("ADVISOR_ROT3_SCIENTIFIC_FAILURE_HANDOFF_END")
        raise
