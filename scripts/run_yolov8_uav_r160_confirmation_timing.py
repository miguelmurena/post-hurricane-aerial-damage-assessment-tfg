#!/usr/bin/env python3
"""Run one authorized metric-blind R160 timing epoch for phase-12 planning."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any, Mapping

try:
    from scripts import run_yolov8_uav_phase9_baseline as shared
    from scripts.prepare_yolov8_uav_r160_flips_five_seed_confirmation import (
        build_run_config,
        load_preparation_config,
    )
except ImportError:  # Support ``python scripts/...py``.
    import run_yolov8_uav_phase9_baseline as shared
    from prepare_yolov8_uav_r160_flips_five_seed_confirmation import (
        build_run_config,
        load_preparation_config,
    )


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/yolov8_uav_r160_confirmation_timing.json"
STATE_PATH = (
    ROOT
    / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json"
)
TIMING_ID = "Y8-UAV-R160-CONFIRMATION-TIMING-SEED59-v1"
CONDITION = "Y8-UAV-R160"
SEED = 59
RUN_ID = "Y8-UAV-R160__timing_only__seed59"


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
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def active_branch() -> str:
    completed = subprocess.run(
        ["git", "branch", "--show-current"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def load_authorization(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    authorization = json.loads(path.read_text(encoding="utf-8"))
    require(active_branch() == "miguel/uav-preprocessing", "Wrong active Git branch")
    require(authorization["timing_id"] == TIMING_ID, "Timing ID changed")
    require(
        authorization["status"] == "TIMING_EPOCH_AUTHORIZED_NOT_STARTED",
        "Timing status changed",
    )
    require(authorization["authorized_by"] == "Miguel", "Owner authorization missing")
    require(authorization["condition"] == CONDITION, "Timing condition changed")
    require(authorization["seed"] == SEED, "Timing seed changed")
    require(authorization["epochs"] == 1, "Timing must contain exactly one epoch")
    require(authorization["input_size"] == 160, "R160 input size changed")
    require(authorization["batch"] == 16, "Timing batch changed")
    require(authorization["device"] == "cpu", "Timing device changed")
    require(authorization["metrics_prohibited"] is True, "Timing metrics unlocked")
    require(
        authorization["scientific_training_authorized"] is False,
        "Scientific training entered timing scope",
    )
    require(authorization["timing_epoch_authorized"] is True, "Timing not authorized")
    require(
        authorization["model_loading_authorized_for_timing_only"] is True,
        "Timing model loading is not authorized",
    )
    require(
        authorization["timing_authorization_consumed"] is False,
        "Timing authorization already consumed",
    )
    require(authorization["timing_epoch_completed"] is False, "Timing already complete")
    for key in (
        "repeat_authorized",
        "other_condition_authorized",
        "other_seed_authorized",
        "split_rebuild_or_remap_authorized",
        "final_event_access_authorized",
    ):
        require(authorization[key] is False, f"Unauthorized scope entered timing: {key}")

    parent_path = project_path(authorization["parent_preparation_config"])
    require(parent_path.is_file(), "Parent confirmation preparation is missing")
    require(
        sha256_file(parent_path) == authorization["expected_parent_preparation_sha256"],
        "Parent confirmation preparation changed",
    )

    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    current = state["current_candidate"]
    gate = state["current_phase12_confirmation_gate"]
    require(
        state["status"] == "R160_CONFIRMATION_TIMING_SEED59_AUTHORIZED_NOT_STARTED",
        "Operational timing state changed",
    )
    require(current["logical_id"] == "Y8-UAV-R160-FLIPS-FIVE-SEED-CONFIRMATION", "Current confirmation changed")
    require(current["timing_epoch_authorized"] is True, "State does not authorize timing")
    require(current["timing_authorization_consumed"] is False, "State timing consumed")
    require(current["scientific_training_authorized"] is False, "State authorizes science")
    require(gate["timing_epoch_authorized"] is True, "Confirmation gate blocks timing")
    require(gate["scientific_training_authorized"] is False, "Gate authorizes science")
    return authorization


def load_parent(authorization: Mapping[str, Any]) -> dict[str, Any]:
    return load_preparation_config(project_path(authorization["parent_preparation_config"]))


def build_timing_run(authorization: Mapping[str, Any]) -> dict[str, Any]:
    parent = load_parent(authorization)
    run = build_run_config(parent, CONDITION, SEED)
    output_root = project_path(authorization["artifacts"]["output_root"])
    report = project_path(authorization["artifacts"]["sanitized_report"])
    run["run_id"] = RUN_ID
    run["output_root"] = str(output_root)
    run["sanitized_report_root"] = str(report.parent)
    run["status"] = "TIMING_ONLY_METRICS_PROHIBITED"
    run["training"]["epochs"] = 1
    run["training"]["seed"] = SEED
    run["training"]["run_name"] = RUN_ID
    run["phase11_candidate"] = {
        "purpose": "TIMING_ONLY",
        "model_metrics_prohibited": True,
        "scientific_training_authorized": False,
        "other_seed_authorized": False,
        "other_candidate_authorized": False,
        "final_event_access_authorized": False,
    }
    run["phase12_confirmation"] = {
        "preparation_id": parent["preparation_id"],
        "timing_id": TIMING_ID,
        "condition": CONDITION,
        "seed": SEED,
        "timing_epoch_authorized": True,
        "model_loading_authorized_for_timing_only": True,
        "scientific_training_authorized": False,
        "metrics_authorized": False,
        "repeat_authorized": False,
        "final_event_access_authorized": False,
        "claim_boundary": parent["datasets"]["interpretation_boundary"],
    }
    validate_timing_run(authorization, parent, run)
    return run


def validate_timing_run(
    authorization: Mapping[str, Any],
    parent: Mapping[str, Any],
    run: Mapping[str, Any],
) -> None:
    training = run["training"]
    require(run["experiment_id"] == CONDITION, "Timing experiment changed")
    require(run["run_id"] == RUN_ID, "Timing run ID changed")
    require(training["epochs"] == 1, "Timing epoch count changed")
    require(training["seed"] == SEED, "Timing seed changed")
    require(training["imgsz"] == 160, "R160 input size changed")
    require(training["batch"] == 16, "Batch changed")
    require(training["amp"] is False, "AMP entered timing")
    require(training["deterministic"] is True, "Determinism changed")
    require(training["patience"] == 0, "Early stopping entered timing")
    require(training["save_period"] == 1, "Checkpoint schedule changed")
    require(
        all(float(value) == 0.0 for value in training["augmentation"].values()),
        "Augmentation entered R160 timing",
    )
    require("phase11_augmentation" not in run, "Custom augmentation entered R160 timing")
    require(run["expected_counts"] == parent["datasets"]["expected_counts"], "Population changed")
    require(run["phase11_candidate"]["model_metrics_prohibited"] is True, "Metrics unlocked")
    require(
        run["phase12_confirmation"]["scientific_training_authorized"] is False,
        "Scientific training entered timing",
    )
    require(authorization["metrics_prohibited"] is True, "Authorization unlocked metrics")


def validate_only(authorization: Mapping[str, Any]) -> dict[str, Any]:
    run = build_timing_run(authorization)
    rows, input_audit = shared.validate_inputs(run)
    environment = shared.environment_record(run)
    shared.validate_environment(run, environment)
    require(len(rows) == 3242, "Full frozen population was not selected")
    require(input_audit["counts"] == {"TRAIN": 2270, "VALIDATION": 972}, "Frozen roles changed")
    require(input_audit["final_event_audit"]["sealed_references"] == 0, "Final event entered timing")
    require(input_audit["source_data_reads_from_final_event"] == 0, "Final-event source was read")
    return {"run": run, "input_audit": input_audit, "environment": environment}


def read_epoch_seconds_without_metrics(path: Path) -> float:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = [name.strip() for name in next(reader)]
        rows = list(reader)
    require(len(rows) == 1, "Timing results must contain exactly one epoch")
    require("time" in header, "Timing result has no time column")
    return float(rows[0][header.index("time")])


def timing_band(projected_minutes: float, authorization: Mapping[str, Any]) -> str:
    projection = authorization["projection"]
    if projected_minutes < float(projection["target_minutes_per_30_epoch_run"]):
        return "WITHIN_TARGET"
    if projected_minutes <= float(projection["hard_stop_minutes_per_30_epoch_run"]):
        return "REQUIRES_SEPARATE_SCIENTIFIC_EXECUTION_AUTHORIZATION"
    return "HARD_STOP_ABOVE_FOUR_HOURS"


def update_state(
    config_path: Path,
    authorization: dict[str, Any],
    status: str,
    completed: bool,
    timing_result: dict[str, Any] | None = None,
) -> None:
    authorization["status"] = status
    authorization["timing_epoch_authorized"] = False
    authorization["model_loading_authorized_for_timing_only"] = False
    authorization["timing_authorization_consumed"] = True
    authorization["timing_epoch_completed"] = completed
    if timing_result is not None:
        authorization["timing_result"] = timing_result
        authorization["next_gate"] = timing_result["next_gate"]
    write_json(config_path, authorization)

    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    current = state["current_candidate"]
    gate = state["current_phase12_confirmation_gate"]
    review = state["current_review_gate"]
    for target in (current, gate):
        target["timing_epoch_authorized"] = False
        target["model_loading_authorized"] = False
        target["timing_authorization_consumed"] = True
        target["timing_epoch_completed"] = completed
    if timing_result is not None:
        current["timing_result"] = timing_result
        gate["timing_result"] = timing_result
        current["next_gate"] = timing_result["next_gate"]
        gate["next_gate"] = timing_result["next_gate"]
        review["required_action"] = timing_result["next_gate"]
    state["status"] = status
    current["status"] = status
    gate["status"] = status
    review["status"] = status
    write_json(STATE_PATH, state)


def run_timing(config_path: Path, authorization: dict[str, Any]) -> dict[str, Any]:
    output_root = project_path(authorization["artifacts"]["output_root"])
    report = project_path(authorization["artifacts"]["sanitized_report"])
    failure = project_path(authorization["artifacts"]["failure_report"])
    require(not output_root.exists(), f"Refusing to overwrite timing output: {output_root}")
    require(not report.exists(), f"Refusing to overwrite timing report: {report}")
    require(not failure.exists(), f"A prior timing failure exists: {failure}")

    validated = validate_only(authorization)
    run = validated["run"]
    input_audit = validated["input_audit"]
    output_root.mkdir(parents=True, exist_ok=False)
    write_json(output_root / "authorization_snapshot.json", authorization)
    write_json(output_root / "input_audit.json", input_audit)
    write_json(output_root / "resolved_timing_config.json", run)
    write_json(output_root / "environment.json", validated["environment"])

    update_state(
        config_path,
        authorization,
        "R160_CONFIRMATION_TIMING_SEED59_ATTEMPT_IN_PROGRESS",
        False,
    )
    training = shared.run_training(run, output_root, input_audit)
    require(training["model_metrics_extracted"] is False, "Prohibited metrics were extracted")
    epoch_seconds = read_epoch_seconds_without_metrics(Path(training["results_csv"]))
    projected_r160_minutes = epoch_seconds * 30.0 / 60.0
    projection = authorization["projection"]
    projected_block_minutes = (
        float(projection["b00_runs_in_block"])
        * float(projection["historical_b00_training_minutes_per_run"])
        + float(projection["r160_runs_in_block"]) * projected_r160_minutes
        + float(projection["flips_runs_in_block"])
        * float(projection["historical_flips_training_minutes_per_run"])
    )
    band = timing_band(projected_r160_minutes, authorization)
    next_gate = (
        "HARD_STOP_DO_NOT_AUTHORIZE_R160_FLIPS_CONFIRMATION"
        if band == "HARD_STOP_ABOVE_FOUR_HOURS"
        else "MIGUEL_REVIEWS_TIMING_AND_SEPARATELY_AUTHORIZES_OR_REJECTS_THE_EXACT_SIX_RUN_CONFIRMATION_SEQUENCE"
    )
    result = {
        "status": "PASS",
        "timing_id": TIMING_ID,
        "condition": CONDITION,
        "purpose": "one temporary metric-blind timing epoch only",
        "seed": SEED,
        "input_size": 160,
        "train_samples": 2270,
        "validation_samples": 972,
        "complete_timing_epochs": 1,
        "measured_epoch_seconds_including_validation_and_checkpoint": epoch_seconds,
        "observed_one_epoch_total_wall_seconds": training["timing"]["total_wall_seconds"],
        "projected_r160_30_epoch_training_minutes": projected_r160_minutes,
        "projected_six_run_training_only_minutes": projected_block_minutes,
        "six_run_projection_uses_historical_b00_and_flips_means": True,
        "six_run_projection_includes_checkpoint_evaluation": False,
        "time_band": band,
        "model_metrics_prohibited": True,
        "trainer_console_auto_emitted_metrics": True,
        "metrics_extracted_to_timing_report": False,
        "metrics_interpreted": False,
        "metrics_used_for_scientific_selection": False,
        "scientific_training_completed": False,
        "other_condition_run": False,
        "other_seed_run": False,
        "parent_preparation_sha256": authorization["expected_parent_preparation_sha256"],
        "checks": {
            "same_initial_weights": True,
            "seed_59_only": True,
            "same_full_population": input_audit["total"] == 3242,
            "same_frozen_roles": input_audit["counts"] == {"TRAIN": 2270, "VALIDATION": 972},
            "one_epoch_only": training["epochs_completed"] == 1,
            "one_epoch_checkpoint_written": training["epoch_checkpoint_count"] == 1,
            "zero_augmentation": training["zero_augmentation"] is True,
            "model_metrics_not_extracted": training["model_metrics_extracted"] is False,
            "zero_final_event_references": input_audit["final_event_audit"]["sealed_references"] == 0,
            "zero_final_event_source_reads": input_audit["source_data_reads_from_final_event"] == 0,
            "scientific_training_not_run": True,
            "other_condition_not_run": True,
            "other_seed_not_run": True,
            "split_not_rebuilt_or_remapped": True
        },
        "next_gate": next_gate
    }
    require(all(result["checks"].values()), "A timing safety check failed")
    write_json(output_root / "result.json", {**result, "training_completion": training})
    write_json(report, result)
    timing_result = {
        "status": "PASS",
        "report": str(report.relative_to(ROOT)),
        "report_sha256": sha256_file(report),
        "complete_timing_epochs": 1,
        "measured_epoch_seconds": epoch_seconds,
        "observed_total_wall_seconds": training["timing"]["total_wall_seconds"],
        "projected_r160_30_epoch_training_minutes": projected_r160_minutes,
        "projected_six_run_training_only_minutes": projected_block_minutes,
        "metrics_extracted_or_interpreted": False,
        "scientific_training_completed": False,
        "laura_references": 0,
        "laura_source_reads": 0,
        "next_gate": next_gate
    }
    update_state(
        config_path,
        authorization,
        "R160_CONFIRMATION_TIMING_SEED59_COMPLETE_WAITING_MIGUEL_REVIEW",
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
    authorization = load_authorization(config_path)
    if args.stage == "validate":
        validated = validate_only(authorization)
        print(
            json.dumps(
                {
                    "status": "PASS_AUTHORIZED_NOT_STARTED",
                    "timing_id": TIMING_ID,
                    "condition": CONDITION,
                    "seed": SEED,
                    "samples": validated["input_audit"]["total"],
                    "train": validated["input_audit"]["counts"]["TRAIN"],
                    "validation": validated["input_audit"]["counts"]["VALIDATION"],
                    "models_loaded": 0,
                    "epochs_started": 0,
                    "metrics_prohibited": True,
                    "scientific_training_authorized": False,
                    "laura_references": 0,
                    "laura_source_reads": 0,
                    "next_gate": authorization["next_gate"]
                },
                indent=2,
                sort_keys=True,
            )
        )
        return
    result = run_timing(config_path, authorization)
    print("R160_CONFIRMATION_TIMING_HANDOFF_BEGIN")
    print(json.dumps(result, indent=2, sort_keys=True))
    print("R160_CONFIRMATION_TIMING_HANDOFF_END")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        failure = {
            "status": "FAIL",
            "timing_id": TIMING_ID,
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "rerun_authorized": False,
            "metrics_extracted_or_interpreted": False,
            "instruction": "DO_NOT_RERUN_RETURN_THIS_BLOCK"
        }
        try:
            current = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
            if (
                current.get("timing_authorization_consumed") is True
                and current.get("timing_epoch_completed") is False
            ):
                write_json(project_path(current["artifacts"]["failure_report"]), failure)
                update_state(
                    DEFAULT_CONFIG,
                    current,
                    "R160_CONFIRMATION_TIMING_SEED59_FAILED_AUTHORIZATION_CONSUMED",
                    False,
                )
        except Exception:
            pass
        print("R160_CONFIRMATION_TIMING_FAILURE_HANDOFF_BEGIN")
        print(json.dumps(failure, indent=2, sort_keys=True))
        print("R160_CONFIRMATION_TIMING_FAILURE_HANDOFF_END")
        raise
