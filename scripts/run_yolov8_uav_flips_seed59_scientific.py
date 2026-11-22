#!/usr/bin/env python3
"""Run exactly one authorized 30-epoch R160+flips seed-59 comparison."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any, Mapping

try:
    from scripts import run_yolov8_uav_phase9_baseline as shared
    from scripts.prepare_yolov8_uav_r160_flips_five_seed_confirmation import (
        load_preparation_config,
        validate_frozen_evidence,
    )
    from scripts.run_yolov8_uav_r160_flips_five_seed_scientific import (
        paired_comparison,
        runtime_run,
        summary_row,
    )
except ImportError:  # Support ``python scripts/...py``.
    import run_yolov8_uav_phase9_baseline as shared
    from prepare_yolov8_uav_r160_flips_five_seed_confirmation import (
        load_preparation_config,
        validate_frozen_evidence,
    )
    from run_yolov8_uav_r160_flips_five_seed_scientific import (
        paired_comparison,
        runtime_run,
        summary_row,
    )


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/yolov8_uav_flips_seed59_scientific.json"
STATE_PATH = ROOT / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json"
CONDITION = "Y8-UAV-A01-FLIPS-HV-R160"
CONTROL = "Y8-UAV-R160"
SEED = 59
EPOCHS = 30
RUN_ID = "Y8-UAV-A01-FLIPS-HV-R160__flips_hv__seed59"
AUTHORIZATION_ID = "Y8-UAV-FLIPS-SEED59-SCIENTIFIC-AUTH-v1"
AUTHORIZED = "FLIPS_SEED59_SCIENTIFIC_AUTHORIZED_NOT_STARTED"
IN_PROGRESS = "FLIPS_SEED59_SCIENTIFIC_IN_PROGRESS_AUTHORIZATION_CONSUMED"
COMPLETE = "FLIPS_SEED59_SCIENTIFIC_COMPLETE_WAITING_MIGUEL_REVIEW"
FAILED = "FLIPS_SEED59_SCIENTIFIC_FAILED_AUTHORIZATION_CONSUMED"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def active_branch() -> str:
    completed = subprocess.run(
        ["git", "branch", "--show-current"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def artifact_paths(config: Mapping[str, Any]) -> tuple[Path, Path, Path, Path, Path]:
    artifacts = config["artifacts"]
    return (
        project_path(artifacts["output_root"]),
        project_path(artifacts["report_root"]),
        project_path(artifacts["failure_report"]),
        project_path(artifacts["handoff_report"]),
        project_path(artifacts["comparison_report"]),
    )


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
    require(authorization_path.is_file(), "R160 seed-59 authorization record is missing")
    require(summary_path.is_file(), "R160 seed-59 control summary is missing")
    require(
        sha256_file(authorization_path)
        == config["expected_r160_seed59_authorization_config_sha256"],
        "R160 seed-59 authorization record changed",
    )
    require(
        sha256_file(summary_path) == config["expected_r160_seed59_summary_sha256"],
        "R160 seed-59 control summary changed",
    )
    authorization = read_json(authorization_path)
    require(
        authorization["status"]
        == "R160_SEED59_SCIENTIFIC_COMPLETE_WAITING_MIGUEL_REVIEW",
        "R160 seed-59 control is not complete",
    )
    require(authorization["authorization_consumed"] is True, "R160 authorization is reusable")
    require(authorization["scientific_training_completed"] is True, "R160 training is incomplete")
    summary = read_json(summary_path)
    require(summary["status"] == "COMPLETE", "R160 seed-59 summary is incomplete")
    require(summary["experiment_id"] == CONTROL, "R160 control condition changed")
    require(summary["training"]["seed"] == SEED, "R160 control seed changed")
    require(all(summary["checks"].values()), "An R160 seed-59 scientific check failed")
    return summary


def validate_existing_artifacts(config: Mapping[str, Any]) -> None:
    output_root, report_root, failure_report, handoff_report, comparison_report = artifact_paths(config)
    require(not output_root.exists(), "Flips seed-59 output already exists; retry is not authorized")
    require(not report_root.exists(), "Flips seed-59 report already exists; retry is not authorized")
    require(not failure_report.exists(), "A prior flips seed-59 attempt already failed")
    require(not handoff_report.exists(), "Flips seed-59 handoff already exists")
    require(not comparison_report.exists(), "Flips seed-59 comparison already exists")


def validate_later_runs_absent(parent: Mapping[str, Any]) -> None:
    for key, value in parent["future_artifacts"]["71"].items():
        require(not project_path(value).exists(), f"Seed-71 artifact exists: {key}")
    for key in ("r160_five_seed_report", "flips_five_seed_report"):
        require(
            not project_path(parent["future_artifacts"][key]).exists(),
            f"Final five-seed report exists: {key}",
        )


def load_authorization(
    path: Path = DEFAULT_CONFIG,
) -> tuple[dict[str, Any], dict[str, Any]]:
    config = read_json(path)
    require(active_branch() == "miguel/uav-preprocessing", "Wrong active Git branch")
    require(config["authorization_id"] == AUTHORIZATION_ID, "Flips authorization ID changed")
    require(config["authorization_date"] == "2026-08-31", "Authorization date changed")
    require(config["authorized_by"] == "Miguel", "Scientific approver changed")
    require(config["status"] == AUTHORIZED, "Flips seed-59 scientific status changed")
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
        "b00_seed59_authorized",
        "r160_seed59_authorized",
        "seed71_authorized",
        "other_seed_authorized",
        "other_candidate_authorized",
        "split_rebuild_or_remap_authorized",
        "external_service_access_authorized",
        "final_event_access_authorized",
    ):
        require(config[key] is False, f"Unauthorized scope entered flips: {key}")

    parent_path = project_path(config["parent_preparation_config"])
    require(parent_path.is_file(), "Parent confirmation preparation is missing")
    require(
        sha256_file(parent_path) == config["expected_parent_preparation_sha256"],
        "Parent confirmation preparation changed",
    )
    parent = load_preparation_config(parent_path)
    validate_superseded_broad_authorization(config)
    validate_r160_control(config)

    state = read_json(STATE_PATH)
    current = state["current_candidate"]
    gate = state["current_phase12_confirmation_gate"]
    relative_config = str(path.relative_to(ROOT))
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
    require(current["future_runs_completed"] == 2, "Completed paired-reference count changed")
    require(gate["status"] == AUTHORIZED, "Phase-12 gate status changed")
    require(gate["authorization_id"] == AUTHORIZATION_ID, "Phase-12 authorization ID changed")
    require(gate["scientific_training_authorized"] is True, "Phase-12 gate blocks flips")
    require(gate["future_runs_completed"] == 2, "Phase-12 completion count changed")
    require(state["final_event_must_remain_sealed"] is True, "Final-event seal changed")
    validate_existing_artifacts(config)
    validate_later_runs_absent(parent)
    return config, parent


def build_run_config(parent: Mapping[str, Any]) -> dict[str, Any]:
    run = runtime_run(parent, CONDITION, SEED)
    require(run["run_id"] == RUN_ID, "Prepared flips run ID changed")
    run["status"] = "PHASE12_FLIPS_SEED59_SCIENTIFIC_IN_PROGRESS"
    run["phase12_confirmation"].update(
        {
            "authorization_id": AUTHORIZATION_ID,
            "authorized_scientific_runs": [RUN_ID],
        }
    )
    run["phase11_candidate"].update(
        {
            "purpose": "PHASE12_FLIPS_SEED59_CONFIRMATION",
            "control": CONTROL,
            "scientific_training_authorized": True,
        }
    )
    training = run["training"]
    require(run["experiment_id"] == CONDITION, "Unexpected experiment ID")
    require(training["epochs"] == EPOCHS, "Scientific run must use 30 epochs")
    require(training["imgsz"] == 160, "Flips must use 160px input")
    require(training["batch"] == 16, "Batch changed")
    require(training["workers"] == 0, "Worker policy changed")
    require(training["seed"] == SEED, "Seed changed")
    require(training["amp"] is False, "AMP changed")
    require(training["deterministic"] is True, "Determinism changed")
    require(training["patience"] == 0, "Early stopping entered science")
    require(training["save_period"] == 1, "Checkpoint schedule changed")
    require(
        all(float(value) == 0.0 for value in training["augmentation"].values()),
        "Unregistered Ultralytics augmentation entered flips",
    )
    profile = run["phase11_augmentation"]
    require(profile["train_only"] is True, "Flips left TRAIN-only scope")
    require(profile["validation_augmentation"] == "none", "Validation augmentation entered")
    require(profile["horizontal_probability"] == 0.5, "Horizontal probability changed")
    require(profile["vertical_probability"] == 0.5, "Vertical probability changed")
    require(profile["interpolation"] == "none", "Interpolation entered flips")
    require(profile["seed"] == SEED, "Flips seed changed")
    require(shared.augmentation_profile(run) == profile, "Shared runner rejected flips")
    require(
        shared.trainer_class_for_config(run).augmentation_profile == profile,
        "Trainer did not bind the registered flips profile",
    )
    return run


def validate_only(
    config: Mapping[str, Any], parent: Mapping[str, Any]
) -> dict[str, Any]:
    validate_frozen_evidence(parent)
    validate_r160_control(config)
    run = build_run_config(parent)
    rows, audit = shared.validate_inputs(run)
    environment = shared.environment_record(run)
    shared.validate_environment(run, environment)
    require(len(rows) == 3242, "Full frozen population was not selected")
    require(audit["counts"] == {"TRAIN": 2270, "VALIDATION": 972}, "Frozen roles changed")
    require(audit["final_event_audit"]["sealed_references"] == 0, "Final event entered science")
    require(audit["source_data_reads_from_final_event"] == 0, "Final-event source was read")
    validate_existing_artifacts(config)
    validate_later_runs_absent(parent)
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
    relative_config = str(DEFAULT_CONFIG.relative_to(ROOT))
    state["status"] = status
    state["confirmation_execution_locked_until_separate_authorization"] = status != AUTHORIZED
    state["next_candidate_locked_until_current_closure"] = True
    state["next_candidate_locked_until_miguel_review"] = True
    next_gate = {
        AUTHORIZED: "RUN_EXACTLY_ONCE_WITH_STAGE_ALL_AND_RETURN_THE_FLIPS_SEED59_HANDOFF",
        IN_PROGRESS: "WAIT_FOR_FLIPS_SEED59_HANDOFF_DO_NOT_START_ANOTHER_RUN",
        COMPLETE: "MIGUEL_REVIEWS_FLIPS_SEED59_BEFORE_SEPARATELY_AUTHORIZING_B00_SEED71",
        FAILED: "RETURN_FAILURE_TO_MIGUEL_DO_NOT_RERUN",
    }[status]
    current.update(
        {
            "authorization_date": "2026-08-31",
            "authorization_id": AUTHORIZATION_ID,
            "authorized_scope": "exactly R160 horizontal/vertical flips seed 59, 30 epochs, third and only current run",
            "candidate_type": "PHASE12_SINGLE_SCIENTIFIC_CANDIDATE_RUN",
            "scientific_config": relative_config,
            "authorized_scientific_runs": [RUN_ID],
            "scientific_training_authorized": status == AUTHORIZED,
            "scientific_authorization_consumed": consumed,
            "scientific_training_completed": completed,
            "scientific_sequence_completed": False,
            "model_loading_authorized": status == AUTHORIZED,
            "status": status,
            "current_run": None if completed else RUN_ID,
            "future_runs_completed": 3 if completed else 2,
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
            "scientific_training_completed": False,
            "model_loading_authorized": status == AUTHORIZED,
            "future_runs_completed": 3 if completed else 2,
            "current_run": None if completed else RUN_ID,
            "next_gate": next_gate,
        }
    )
    if result is not None and status == COMPLETE:
        current["flips_seed59_result"] = dict(result)
        gate["flips_seed59_result"] = dict(result)
    elif result is not None and status == FAILED:
        current["flips_seed59_failure"] = dict(result)
        gate["flips_seed59_failure"] = dict(result)
    state["current_review_gate"].update(
        {
            "status": status,
            "formal_decision": "FLIPS FIVE-SEED CONFIRMATION INCOMPLETE; NO PIPELINE DECISION",
            "required_action": next_gate,
        }
    )
    state["next_family_after_current_if_separately_authorized"] = (
        "ONLY B00 SEED 71 MAY BE PREPARED NEXT, AFTER MIGUEL REVIEWS FLIPS SEED 59 AND AUTHORIZES IT SEPARATELY"
    )
    write_json(STATE_PATH, state)


def consume_authorization(config_path: Path, config: dict[str, Any]) -> None:
    require(config["status"] == AUTHORIZED, "Authorization cannot be consumed from this state")
    config["status"] = IN_PROGRESS
    config["scientific_training_authorized"] = False
    config["authorization_consumed"] = True
    config["model_loading_authorized"] = False
    write_json(config_path, config)
    update_operational_state(IN_PROGRESS, consumed=True, completed=False)


def complete_authorization(
    config_path: Path,
    config: dict[str, Any],
    result: Mapping[str, Any],
) -> None:
    config["status"] = COMPLETE
    config["scientific_training_authorized"] = False
    config["authorization_consumed"] = True
    config["scientific_training_completed"] = True
    config["model_loading_authorized"] = False
    config["scientific_result"] = dict(result)
    config["next_gate"] = result["next_gate"]
    write_json(config_path, config)
    update_operational_state(COMPLETE, consumed=True, completed=True, result=result)


def mark_failed(config_path: Path, error: Exception) -> None:
    config = read_json(config_path)
    if config.get("authorization_consumed") is not True:
        return
    if config.get("scientific_training_completed") is True:
        return
    config["status"] = FAILED
    config["scientific_training_authorized"] = False
    config["model_loading_authorized"] = False
    failure = {
        "status": FAILED,
        "condition": CONDITION,
        "seed": SEED,
        "error_type": type(error).__name__,
        "error_message": str(error),
        "authorization_consumed": True,
        "retry_authorized": False,
        "next_gate": "RETURN_FAILURE_TO_MIGUEL_DO_NOT_RERUN",
    }
    config["scientific_failure"] = failure
    config["next_gate"] = failure["next_gate"]
    write_json(config_path, config)
    write_json(artifact_paths(config)[2], failure)
    update_operational_state(FAILED, consumed=True, completed=False, result=failure)


def run_scientific(
    config_path: Path,
    config: dict[str, Any],
    parent: Mapping[str, Any],
) -> dict[str, Any]:
    validated = validate_only(config, parent)
    run = validated["run"]
    rows = validated["rows"]
    audit = validated["audit"]
    environment = validated["environment"]
    output_root, report_root, _, handoff_report, comparison_report = artifact_paths(config)
    output_root.mkdir(parents=True, exist_ok=False)
    write_json(output_root / "authorization_snapshot.json", config)
    write_json(output_root / "input_audit.json", audit)
    write_json(output_root / "resolved_phase12_flips_seed59_config.json", run)
    write_json(output_root / "environment.json", environment)

    # Consume the one-shot permission immediately before the first model load.
    consume_authorization(config_path, config)
    training = shared.run_training(run, output_root, audit)
    require(training["epochs_completed"] == EPOCHS, "Scientific training did not complete 30 epochs")
    require(training["epoch_checkpoint_count"] == EPOCHS, "Scientific training lacks 30 checkpoints")
    require(training["model_metrics_extracted"] is True, "Scientific metrics remained locked")
    require(training["zero_augmentation"] is False, "Registered flips were not used")
    require(
        training["registered_augmentation_profile"] == run["phase11_augmentation"],
        "Flips profile changed",
    )

    summary = shared.run_evaluation(run, output_root, rows, audit, training)
    require(summary["status"] == "COMPLETE", "Scientific evaluation did not complete")
    require(all(summary["checks"].values()), "A scientific exit check failed")
    summary["phase12_confirmation"] = copy.deepcopy(run["phase12_confirmation"])
    summary["phase12_confirmation"]["run_completed"] = True
    write_json(output_root / "summary.json", summary)
    sanitized = shared.sanitized_summary(summary)
    write_json(report_root / "summary.json", sanitized)

    candidate = summary_row(sanitized)
    control = summary_row(validate_r160_control(config))
    comparison = paired_comparison(candidate, control)
    write_json(comparison_report, comparison)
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
        "individual_pipeline_decision": "NONE_FIVE_SEED_CONFIRMATION_INCOMPLETE",
        "five_seed_flips_decision": "PENDING_SEED71_AND_REQUIRED_SEQUENCE",
        "scientific_authorization_consumed": True,
        "b00_seed59_complete": True,
        "r160_seed59_complete": True,
        "flips_seed59_run": True,
        "seed71_run": False,
        "repeat_authorized": False,
        "laura_references": 0,
        "laura_source_reads": 0,
        "summary_report": str((report_root / "summary.json").relative_to(ROOT)),
        "summary_report_sha256": sha256_file(report_root / "summary.json"),
        "comparison_report": str(comparison_report.relative_to(ROOT)),
        "comparison_report_sha256": sha256_file(comparison_report),
        "claim_boundary": parent["datasets"]["interpretation_boundary"],
        "next_gate": "MIGUEL_REVIEWS_FLIPS_SEED59_BEFORE_SEPARATELY_AUTHORIZING_B00_SEED71",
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
            "projected_training_minutes": config["scientific_design"]["projected_training_minutes_mean_seeds17_29_43"],
            "projected_total_minutes_including_fresh_checkpoint_evaluation": config["scientific_design"]["projected_total_minutes_including_fresh_checkpoint_evaluation"],
            "models_loaded": 0,
            "epochs_started": 0,
            "scientific_metrics_authorized": True,
            "horizontal_flip_probability": 0.5,
            "vertical_flip_probability": 0.5,
            "independent_axis_draws": True,
            "train_only_augmentation": True,
            "validation_augmentation": "none",
            "b00_seed59_complete": True,
            "r160_seed59_complete": True,
            "flips_seed59_authorized": True,
            "seed71_authorized": False,
            "repeat_authorized": False,
            "laura_references": 0,
            "laura_source_reads": 0,
            "next_gate": config["next_gate"],
        }
        print("FLIPS_SEED59_SCIENTIFIC_PREFLIGHT_BEGIN")
        print(json.dumps(result, indent=2, sort_keys=True))
        print("FLIPS_SEED59_SCIENTIFIC_PREFLIGHT_END")
        return
    try:
        result = run_scientific(config_path, config, parent)
    except Exception as exc:
        mark_failed(config_path, exc)
        raise
    print("FLIPS_SEED59_SCIENTIFIC_HANDOFF_BEGIN")
    print(json.dumps(result, indent=2, sort_keys=True))
    print("FLIPS_SEED59_SCIENTIFIC_HANDOFF_END")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("FLIPS_SEED59_SCIENTIFIC_FAILURE_HANDOFF_BEGIN")
        print(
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
        print("FLIPS_SEED59_SCIENTIFIC_FAILURE_HANDOFF_END")
        raise
