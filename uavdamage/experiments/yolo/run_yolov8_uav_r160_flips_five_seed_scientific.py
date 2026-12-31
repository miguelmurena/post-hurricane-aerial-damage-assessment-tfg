#!/usr/bin/env python3
"""Run the one-shot six-run R160/flips phase-12 confirmation."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import statistics
import subprocess
from pathlib import Path
from typing import Any, Mapping, Sequence

from uavdamage._logging import get_logger
from uavdamage._paths import ROOT
from uavdamage.experiments.yolo import run_yolov8_uav_phase9_baseline as yolo_baseline
from uavdamage.experiments.yolo.prepare_yolov8_uav_r160_flips_five_seed_confirmation import (
    CONDITIONS,
    NEW_SEEDS,
    build_run_config as build_prepared_run,
    load_preparation_config,
    paired_t_interval_95,
    validate_preparation,
)

logger = get_logger(__name__)

shared = yolo_baseline  # Historical module alias.


DEFAULT_CONFIG = ROOT / "configs/yolov8_uav_r160_flips_five_seed_scientific.json"
STATE_PATH = ROOT / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json"
SEEDS = (17, 29, 43, 59, 71)
SEQUENCE = tuple((seed, condition) for seed in NEW_SEEDS for condition in CONDITIONS)
AUTHORIZED = "SCIENTIFIC_SIX_RUN_SEQUENCE_AUTHORIZED_NOT_STARTED"
IN_PROGRESS = "SCIENTIFIC_SIX_RUN_SEQUENCE_IN_PROGRESS"
COMPLETE = "SCIENTIFIC_SIX_RUN_SEQUENCE_COMPLETE_WAITING_MIGUEL_REVIEW"
FAILED = "SCIENTIFIC_SIX_RUN_SEQUENCE_FAILED_NO_RETRY_AUTHORIZED"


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
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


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


def run_key(condition: str, seed: int) -> tuple[str, int]:
    return condition, seed


def expected_run_id(condition: str, seed: int) -> str:
    slugs = {
        "Y8-UAV-B00": "baseline_no_augmentation",
        "Y8-UAV-R160": "resolution_160",
        "Y8-UAV-A01-FLIPS-HV-R160": "flips_hv",
    }
    return f"{condition}__{slugs[condition]}__seed{seed}"


def run_record(config: Mapping[str, Any], condition: str, seed: int) -> dict[str, Any]:
    matches = [
        row
        for row in config["runs"]
        if row["condition"] == condition and int(row["seed"]) == seed
    ]
    require(len(matches) == 1, f"Missing unique authorization row for {condition} seed {seed}")
    return matches[0]


def load_authorization(path: Path = DEFAULT_CONFIG) -> tuple[dict[str, Any], dict[str, Any]]:
    config = read_json(path)
    require(active_branch() == "miguel/uav-preprocessing", "Wrong active Git branch")
    require(
        config["authorization_id"] == "Y8-UAV-R160-FLIPS-FIVE-SEED-SCIENTIFIC-AUTH-v1",
        "Authorization ID changed",
    )
    require(config["authorization_date"] == "2026-08-30", "Authorization date changed")
    require(config["authorized_by"] == "Miguel", "Scientific approver changed")
    require(config["status"] in {AUTHORIZED, IN_PROGRESS}, "Scientific sequence status changed")
    require(config["scientific_metrics_authorized"] is True, "Scientific metrics are locked")
    require(config["repeat_authorized"] is False, "A retry entered scope")
    require(config["other_seed_authorized"] is False, "Another seed entered scope")
    require(config["other_candidate_authorized"] is False, "Another candidate entered scope")
    require(config["split_rebuild_or_remap_authorized"] is False, "Frozen split changed")
    require(config["external_service_access_authorized"] is False, "External service entered scope")
    require(config["final_event_access_authorized"] is False, "Final event entered scope")
    require(
        tuple(config["execution_order"])
        == tuple(expected_run_id(condition, seed) for seed, condition in SEQUENCE),
        "Execution order changed",
    )
    design = config["scientific_design"]
    require(design["total_runs"] == 6 and design["total_epochs"] == 180, "Scientific run budget changed")
    require(design["epochs_per_run"] == 30, "Epoch budget changed")
    require(design["checkpoint_threshold_pairs_per_run"] == 570, "Evaluation grid changed")
    require(design["device"] == "cpu" and design["batch"] == 16, "Compute configuration changed")
    require(design["amp"] is False and design["deterministic"] is True, "Determinism configuration changed")

    parent_path = project_path(config["parent_preparation_config"])
    require(
        sha256_file(parent_path) == config["expected_parent_preparation_sha256"], "Parent preparation changed"
    )
    timing_path = project_path(config["timing_report"])
    require(sha256_file(timing_path) == config["expected_timing_report_sha256"], "Timing evidence changed")
    parent = load_preparation_config(parent_path)
    require(tuple(parent["new_seeds"]) == NEW_SEEDS, "Prepared seeds changed")
    require(tuple(parent["conditions"]) == CONDITIONS, "Prepared conditions changed")

    state = read_json(STATE_PATH)
    require(
        state["current_candidate"]["logical_id"] == "Y8-UAV-R160-FLIPS-FIVE-SEED-CONFIRMATION",
        "Confirmation is not current",
    )
    require(state["final_event_must_remain_sealed"] is True, "Final-event seal changed")
    if config["status"] == AUTHORIZED:
        require(config["scientific_training_authorized"] is True, "Scientific sequence is not authorized")
        require(config["authorization_consumed"] is False, "Scientific authorization was consumed")
        require(config["sequence_execution_in_progress"] is False, "Sequence already started")
        require(state["status"] == AUTHORIZED, "Operational authorization state changed")
    else:
        require(config["scientific_training_authorized"] is False, "Consumed authorization remained reusable")
        require(config["authorization_consumed"] is True, "In-progress authorization is not consumed")
        require(config["sequence_execution_in_progress"] is True, "In-progress marker is missing")
        require(state["status"] == IN_PROGRESS, "Operational in-progress state changed")
    return config, parent


def runtime_run(parent: Mapping[str, Any], condition: str, seed: int) -> dict[str, Any]:
    run = build_prepared_run(parent, condition, seed)
    require(run["run_id"] == expected_run_id(condition, seed), "Prepared run ID changed")
    run["status"] = "PHASE12_SCIENTIFIC_IN_PROGRESS"
    gate = run["phase12_confirmation"]
    gate.update(
        {
            "scientific_training_authorized": True,
            "model_loading_authorized": True,
            "metrics_authorized": True,
            "authorization_id": "Y8-UAV-R160-FLIPS-FIVE-SEED-SCIENTIFIC-AUTH-v1",
        }
    )
    run["phase11_candidate"] = {
        "purpose": "PHASE12_FIVE_SEED_CONFIRMATION",
        "control": (
            "Y8-UAV-B00"
            if condition == "Y8-UAV-R160"
            else "Y8-UAV-R160"
            if condition == "Y8-UAV-A01-FLIPS-HV-R160"
            else "PAIRED_REFERENCE"
        ),
        "model_metrics_prohibited": False,
        "scientific_training_authorized": True,
        "other_seed_authorized": False,
        "other_candidate_authorized": False,
        "final_event_access_authorized": False,
    }
    run["phase11_screen"] = {
        "candidate_id": condition,
        "family": "PHASE12_CONFIRMATION",
        "seed": seed,
        "decision_label": "PENDING_FIVE_SEED_AGGREGATION",
        "keep_allowed_from_individual_run": False,
        "repeat_authorized": False,
        "claim_boundary": parent["datasets"]["interpretation_boundary"],
    }
    training = run["training"]
    require(training["epochs"] == 30 and training["seed"] == seed, "Training budget changed")
    require(training["batch"] == 16 and training["amp"] is False, "Training configuration changed")
    require(
        training["deterministic"] is True and training["patience"] == 0, "Determinism or early stopping changed"
    )
    require(training["save_period"] == 1, "Checkpoint schedule changed")
    require(
        all(float(value) == 0.0 for value in training["augmentation"].values()),
        "Ultralytics augmentation entered science",
    )
    require(training["imgsz"] == (96 if condition == "Y8-UAV-B00" else 160), "Input size changed")
    if condition == "Y8-UAV-A01-FLIPS-HV-R160":
        require(run["phase11_augmentation"]["seed"] == seed, "Flips seed changed")
        require(
            yolo_baseline.augmentation_profile(run) == run["phase11_augmentation"],
            "Shared runner rejected flips",
        )
        require(
            yolo_baseline.trainer_class_for_config(run).augmentation_profile == run["phase11_augmentation"],
            "Trainer did not bind flips",
        )
    else:
        require("phase11_augmentation" not in run, "Custom augmentation entered a control")
    return run


def validate_runtime_run(parent: Mapping[str, Any], condition: str, seed: int) -> dict[str, Any]:
    run = runtime_run(parent, condition, seed)
    rows, audit = yolo_baseline.validate_inputs(run)
    environment = yolo_baseline.environment_record(run)
    yolo_baseline.validate_environment(run, environment)
    require(len(rows) == 3242, "Full frozen population was not selected")
    require(audit["counts"] == {"TRAIN": 2270, "VALIDATION": 972}, "Frozen roles changed")
    require(audit["final_event_audit"]["sealed_references"] == 0, "Final event entered science")
    require(audit["source_data_reads_from_final_event"] == 0, "Final-event source was read")
    return {"run": run, "rows": rows, "audit": audit, "environment": environment}


def validate_preflight(config: Mapping[str, Any], parent: Mapping[str, Any]) -> dict[str, Any]:
    require(config["status"] == AUTHORIZED, "Fresh preflight requires unused authorization")
    prepared = validate_preparation(parent)
    require(prepared["status"] == "PASS_PREPARED_NO_TRAINING", "Parent preparation no longer passes")
    for seed, condition in SEQUENCE:
        validated = validate_runtime_run(parent, condition, seed)
        require(validated["audit"]["total"] == 3242, "Runtime population changed")
        require(run_record(config, condition, seed)["status"] == "PENDING", "A run is no longer pending")
    for key in ("progress_report", "failure_report", "final_handoff"):
        require(not project_path(config["artifacts"][key]).exists(), f"Sequence artifact already exists: {key}")
    return {
        "status": "PASS_AUTHORIZED_ZERO_EPOCH_PREFLIGHT",
        "runs_authorized": 6,
        "samples_per_run": 3242,
        "train_per_run": 2270,
        "validation_per_run": 972,
        "models_loaded": 0,
        "epochs_started": 0,
        "scientific_metrics_computed": 0,
        "laura_references": 0,
        "laura_source_reads": 0,
        "next_gate": config["next_gate"],
    }


def update_operational_state(status: str, completed_runs: int, current_run: str | None) -> None:
    state = read_json(STATE_PATH)
    state["status"] = status
    state["confirmation_execution_locked_until_separate_authorization"] = False
    candidate = state["current_candidate"]
    candidate.update(
        {
            "candidate_type": "PHASE12_PAIRED_CONFIRMATION_SCIENTIFIC_SEQUENCE",
            "scientific_config": DEFAULT_CONFIG.relative_to(ROOT).as_posix(),
            "scientific_training_authorized": status == AUTHORIZED,
            "scientific_authorization_consumed": status in {IN_PROGRESS, COMPLETE, FAILED},
            "scientific_sequence_completed": status == COMPLETE,
            "model_loading_authorized": status == AUTHORIZED,
            "status": status,
            "current_run": current_run,
            "future_runs_completed": completed_runs,
            "next_gate": (
                "RUN_EXACTLY_ONCE_WITH_STAGE_ALL_AND_RETURN_THE_FINAL_HANDOFF"
                if status == AUTHORIZED
                else "WAIT_FOR_SIX_RUN_SEQUENCE_AND_OWNER_REVIEW"
            ),
        }
    )
    gate = state["current_phase12_confirmation_gate"]
    gate.update(
        {
            "status": status,
            "scientific_config": DEFAULT_CONFIG.relative_to(ROOT).as_posix(),
            "scientific_training_authorized": status == AUTHORIZED,
            "scientific_authorization_consumed": status in {IN_PROGRESS, COMPLETE, FAILED},
            "model_loading_authorized": status == AUTHORIZED,
            "future_runs_completed": completed_runs,
            "current_run": current_run,
            "next_gate": candidate["next_gate"],
        }
    )
    review = state["current_review_gate"]
    review.update(
        {
            "status": status,
            "required_action": candidate["next_gate"],
            "formal_decision": (
                "FIVE-SEED SCIENTIFIC CONFIRMATION AUTHORIZED; RESULT PENDING"
                if status in {AUTHORIZED, IN_PROGRESS}
                else review.get("formal_decision", "RESULT PENDING")
            ),
        }
    )
    state["next_family_after_current_if_separately_authorized"] = (
        "NO NEXT CANDIDATE IS AUTHORIZED; COMPLETE AND REVIEW THE R160/FLIPS FIVE-SEED CONFIRMATION"
    )
    write_json(STATE_PATH, state)


def save_authorization(path: Path, config: dict[str, Any]) -> None:
    write_json(path, config)


def consume_authorization(path: Path, config: dict[str, Any]) -> None:
    require(config["status"] == AUTHORIZED, "Authorization cannot be consumed from this state")
    config["status"] = IN_PROGRESS
    config["scientific_training_authorized"] = False
    config["authorization_consumed"] = True
    config["sequence_execution_in_progress"] = True
    save_authorization(path, config)
    update_operational_state(IN_PROGRESS, 0, config["execution_order"][0])
    write_json(
        project_path(config["artifacts"]["progress_report"]),
        {
            "status": IN_PROGRESS,
            "authorization_id": config["authorization_id"],
            "completed_runs": 0,
            "total_runs": 6,
            "current_run": config["execution_order"][0],
            "laura_references": 0,
            "laura_source_reads": 0,
        },
    )


def sanitized_summary_path(parent: Mapping[str, Any], condition: str, seed: int) -> Path:
    if seed in (17, 29, 43):
        if condition in ("Y8-UAV-B00", "Y8-UAV-R160"):
            return project_path(parent["existing_seed_summaries"][condition][str(seed)][0])
        suffix = "" if seed == 17 else f"/seed{seed}"
        return ROOT / f"reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160{suffix}/summary.json"
    artifacts = parent["future_artifacts"][str(seed)]
    key = {
        "Y8-UAV-B00": "b00_report",
        "Y8-UAV-R160": "r160_report",
        "Y8-UAV-A01-FLIPS-HV-R160": "flips_report",
    }[condition]
    return project_path(artifacts[key]) / "summary.json"


def summary_row(summary: Mapping[str, Any]) -> dict[str, Any]:
    require(summary["status"] == "COMPLETE", "Scientific summary is incomplete")
    require(all(bool(value) for value in summary["checks"].values()), "A scientific summary check failed")
    sources = summary["metrics_by_source"]
    require(len(sources) == 5, "Expected five source metrics")
    pooled = summary["pooled_metrics"]
    classes = pooled["class_metrics"]
    return {
        "experiment_id": summary["experiment_id"],
        "seed": int(summary["training"]["seed"]),
        "selected_epoch": int(summary["selected_checkpoint"]["epoch"]),
        "selected_confidence_threshold": float(summary["selected_checkpoint"]["confidence_threshold"]),
        "equal_source_macro_f1": statistics.fmean(float(row["macro_f1"]) for row in sources.values()),
        "source_macro_f1": {name: float(row["macro_f1"]) for name, row in sorted(sources.items())},
        "pooled_macro_f1": float(pooled["macro_f1"]),
        "pooled_weighted_f1": float(pooled["weighted_f1"]),
        "balanced_accuracy": float(pooled["balanced_accuracy"]),
        "major_recall": float(classes["major damage"]["recall"]),
        "destroyed_recall": float(classes["destroyed"]["recall"]),
        "dangerous_false_negative_count": int(pooled["dangerous_false_negative_count"]),
        "building_coverage": float(pooled["building_coverage"]),
        "ignore_aware_dice": float(pooled["ignore_aware_dice"]),
        "ignore_aware_foreground_mean_iou": float(pooled["ignore_aware_foreground_mean_iou"]),
        "ignore_aware_mask_map50_95": float(pooled["ignore_aware_mask_map50_95"]),
        "all_scientific_checks_pass": True,
    }


def paired_comparison(candidate: Mapping[str, Any], control: Mapping[str, Any]) -> dict[str, Any]:
    require(candidate["seed"] == control["seed"], "Comparison seeds differ")
    metrics = (
        "equal_source_macro_f1",
        "pooled_macro_f1",
        "pooled_weighted_f1",
        "balanced_accuracy",
        "major_recall",
        "destroyed_recall",
        "dangerous_false_negative_count",
        "building_coverage",
        "ignore_aware_dice",
        "ignore_aware_foreground_mean_iou",
        "ignore_aware_mask_map50_95",
    )
    return {
        "status": "PASS",
        "seed": candidate["seed"],
        "candidate_id": candidate["experiment_id"],
        "control_id": control["experiment_id"],
        "selected_checkpoint": {
            "candidate_epoch": candidate["selected_epoch"],
            "candidate_confidence": candidate["selected_confidence_threshold"],
            "control_epoch": control["selected_epoch"],
            "control_confidence": control["selected_confidence_threshold"],
        },
        "metrics": {
            metric: {
                "candidate": candidate[metric],
                "control": control[metric],
                "delta": float(candidate[metric]) - float(control[metric]),
            }
            for metric in metrics
        },
        "source_macro_f1_delta": {
            source: candidate["source_macro_f1"][source] - control["source_macro_f1"][source]
            for source in candidate["source_macro_f1"]
        },
        "all_scientific_checks_pass": bool(
            candidate["all_scientific_checks_pass"] and control["all_scientific_checks_pass"]
        ),
        "laura_references": 0,
        "laura_source_reads": 0,
    }


def comparison_path(parent: Mapping[str, Any], condition: str, seed: int) -> Path:
    artifacts = parent["future_artifacts"][str(seed)]
    if condition == "Y8-UAV-R160":
        return project_path(artifacts["r160_report"]) / f"comparison_to_b00_seed{seed}.json"
    require(condition == "Y8-UAV-A01-FLIPS-HV-R160", "B00 has no candidate comparison")
    return project_path(artifacts["flips_report"]) / f"comparison_to_r160_seed{seed}.json"


def run_one(
    authorization_path: Path,
    config: dict[str, Any],
    parent: Mapping[str, Any],
    condition: str,
    seed: int,
) -> dict[str, Any]:
    record = run_record(config, condition, seed)
    require(record["status"] == "PENDING", "Run is not pending; retry is not authorized")
    validated = validate_runtime_run(parent, condition, seed)
    run = validated["run"]
    rows = validated["rows"]
    audit = validated["audit"]
    environment = validated["environment"]
    output_root = project_path(run["output_root"])
    report_root = project_path(run["sanitized_report_root"])
    require(not output_root.exists(), "Scientific output already exists; retry is not authorized")
    require(not report_root.exists(), "Scientific report already exists; retry is not authorized")
    output_root.mkdir(parents=True, exist_ok=False)
    write_json(
        output_root / "authorization_snapshot.json",
        {"authorization_id": config["authorization_id"], "condition": condition, "seed": seed},
    )
    write_json(output_root / "input_audit.json", audit)
    write_json(output_root / "resolved_phase12_config.json", run)
    write_json(output_root / "environment.json", environment)
    record["status"] = "IN_PROGRESS"
    config["current_run"] = run["run_id"]
    save_authorization(authorization_path, config)

    training = yolo_baseline.run_training(run, output_root, audit)
    require(training["epochs_completed"] == 30, "Scientific run did not complete 30 epochs")
    require(training["epoch_checkpoint_count"] == 30, "Scientific run lacks 30 checkpoints")
    require(training["model_metrics_extracted"] is True, "Scientific metrics remained locked")
    summary = yolo_baseline.run_evaluation(run, output_root, rows, audit, training)
    require(summary["status"] == "COMPLETE", "Scientific evaluation did not complete")
    require(all(summary["checks"].values()), "A scientific exit check failed")
    summary["phase12_confirmation"] = copy.deepcopy(run["phase12_confirmation"])
    summary["phase12_confirmation"]["run_completed"] = True
    write_json(output_root / "summary.json", summary)
    sanitized = yolo_baseline.sanitized_summary(summary)
    write_json(report_root / "summary.json", sanitized)

    if condition != "Y8-UAV-B00":
        control_condition = "Y8-UAV-B00" if condition == "Y8-UAV-R160" else "Y8-UAV-R160"
        control = summary_row(read_json(sanitized_summary_path(parent, control_condition, seed)))
        candidate = summary_row(sanitized)
        comparison = paired_comparison(candidate, control)
        write_json(comparison_path(parent, condition, seed), comparison)
        record["comparison_report"] = comparison_path(parent, condition, seed).relative_to(ROOT).as_posix()
        record["primary_delta"] = comparison["metrics"]["equal_source_macro_f1"]["delta"]

    record.update(
        {
            "status": "COMPLETE",
            "summary_report": (report_root / "summary.json").relative_to(ROOT).as_posix(),
            "summary_sha256": sha256_file(report_root / "summary.json"),
            "selected_epoch": int(summary["selected_checkpoint"]["epoch"]),
            "selected_confidence_threshold": float(summary["selected_checkpoint"]["confidence_threshold"]),
            "training_wall_minutes": float(summary["training"]["wall_minutes"]),
        }
    )
    completed = sum(row["status"] == "COMPLETE" for row in config["runs"])
    next_run = config["execution_order"][completed] if completed < 6 else None
    config["current_run"] = next_run
    save_authorization(authorization_path, config)
    update_operational_state(IN_PROGRESS, completed, next_run)
    write_json(
        project_path(config["artifacts"]["progress_report"]),
        {
            "status": IN_PROGRESS,
            "completed_runs": completed,
            "total_runs": 6,
            "current_run": next_run,
            "last_completed_run": run["run_id"],
            "last_selected_epoch": record["selected_epoch"],
            "last_selected_confidence_threshold": record["selected_confidence_threshold"],
            "laura_references": 0,
            "laura_source_reads": 0,
        },
    )
    logger.info("PHASE12_RUN_HANDOFF_BEGIN", extra={"flush": True})
    logger.info(
        json.dumps({"status": "PASS", "completed_runs": completed, "run": record}, indent=2, sort_keys=True),
        extra={"flush": True},
    )
    logger.info("PHASE12_RUN_HANDOFF_END", extra={"flush": True})
    return record


def leave_one_out_means(values: Sequence[float]) -> list[float]:
    return [
        statistics.fmean(value for index, value in enumerate(values) if index != omitted)
        for omitted in range(len(values))
    ]


def five_seed_confirmation(
    parent: Mapping[str, Any], candidate_condition: str, control_condition: str
) -> dict[str, Any]:
    candidate_rows = []
    control_rows = []
    paired = []
    for seed in SEEDS:
        candidate = summary_row(read_json(sanitized_summary_path(parent, candidate_condition, seed)))
        control = summary_row(read_json(sanitized_summary_path(parent, control_condition, seed)))
        require(candidate["seed"] == seed and control["seed"] == seed, "Five-seed summary order changed")
        candidate_rows.append(candidate)
        control_rows.append(control)
        paired.append(paired_comparison(candidate, control))

    primary = [row["metrics"]["equal_source_macro_f1"]["delta"] for row in paired]
    major = [row["metrics"]["major_recall"]["delta"] for row in paired]
    destroyed = [row["metrics"]["destroyed_recall"]["delta"] for row in paired]
    sources = sorted(candidate_rows[0]["source_macro_f1"])
    source_means = {
        source: statistics.fmean(
            candidate_rows[index]["source_macro_f1"][source] - control_rows[index]["source_macro_f1"][source]
            for index in range(5)
        )
        for source in sources
    }
    seed_leave_one_out = leave_one_out_means(primary)
    source_leave_one_out = [
        statistics.fmean(value for source, value in source_means.items() if source != omitted)
        for omitted in sources
    ]
    interval = paired_t_interval_95(primary)
    rule = parent["confirmation_rule"]
    checks = {
        "mean_primary_delta_at_least_0p01": interval["mean"] >= float(rule["minimum_mean_primary_delta"]),
        "paired_95_percent_interval_above_zero": interval["ci95_low"] > 0.0,
        "no_source_mean_drop_below_minus_0p02": min(source_means.values())
        >= -float(rule["maximum_mean_source_macro_f1_drop"]),
        "mean_major_recall_drop_within_0p05": statistics.fmean(major)
        >= -float(rule["maximum_major_recall_drop"]),
        "mean_destroyed_recall_drop_within_0p05": statistics.fmean(destroyed)
        >= -float(rule["maximum_destroyed_recall_drop"]),
        "positive_after_removing_each_seed": min(seed_leave_one_out) > 0.0,
        "positive_after_removing_each_source": min(source_leave_one_out) > 0.0,
        "all_scientific_checks_pass": all(
            row["all_scientific_checks_pass"] for row in (*candidate_rows, *control_rows)
        ),
    }
    decision = "KEEP" if all(checks.values()) else "REJECT"
    mean_metric_names = (
        "equal_source_macro_f1",
        "pooled_macro_f1",
        "pooled_weighted_f1",
        "balanced_accuracy",
        "major_recall",
        "destroyed_recall",
        "dangerous_false_negative_count",
        "building_coverage",
        "ignore_aware_dice",
        "ignore_aware_foreground_mean_iou",
        "ignore_aware_mask_map50_95",
    )
    return {
        "status": "COMPLETE",
        "phase": 12,
        "candidate_id": candidate_condition,
        "control_id": control_condition,
        "seeds": list(SEEDS),
        "decision": decision,
        "primary_metric": "equal_source_macro_f1",
        "paired_seed_results": paired,
        "primary_delta_interval": interval,
        "mean_primary_delta": interval["mean"],
        "mean_major_recall_delta": statistics.fmean(major),
        "mean_destroyed_recall_delta": statistics.fmean(destroyed),
        "mean_dangerous_false_negative_delta": statistics.fmean(
            row["metrics"]["dangerous_false_negative_count"]["delta"] for row in paired
        ),
        "mean_source_macro_f1_delta": source_means,
        "leave_one_seed_out_primary_means": dict(
            zip((str(seed) for seed in SEEDS), seed_leave_one_out, strict=True)
        ),
        "leave_one_source_out_primary_means": dict(zip(sources, source_leave_one_out, strict=True)),
        "candidate_mean_metrics": {
            name: statistics.fmean(float(row[name]) for row in candidate_rows) for name in mean_metric_names
        },
        "control_mean_metrics": {
            name: statistics.fmean(float(row[name]) for row in control_rows) for name in mean_metric_names
        },
        "confirmation_checks": checks,
        "claim_boundary": parent["datasets"]["interpretation_boundary"],
        "laura_references": 0,
        "laura_source_reads": 0,
    }


def aggregate_and_complete(
    authorization_path: Path, config: dict[str, Any], parent: Mapping[str, Any]
) -> dict[str, Any]:
    require(all(row["status"] == "COMPLETE" for row in config["runs"]), "Not all six runs are complete")
    r160 = five_seed_confirmation(parent, "Y8-UAV-R160", "Y8-UAV-B00")
    flips = five_seed_confirmation(parent, "Y8-UAV-A01-FLIPS-HV-R160", "Y8-UAV-R160")
    write_json(project_path(parent["future_artifacts"]["r160_five_seed_report"]), r160)
    write_json(project_path(parent["future_artifacts"]["flips_five_seed_report"]), flips)
    handoff = {
        "status": "PASS",
        "authorization_id": config["authorization_id"],
        "completed_runs": 6,
        "completed_epochs": 180,
        "checkpoint_threshold_pairs_evaluated": 3420,
        "r160_decision_vs_b00": r160["decision"],
        "r160_mean_primary_delta": r160["mean_primary_delta"],
        "r160_primary_ci95": r160["primary_delta_interval"],
        "flips_decision_vs_r160": flips["decision"],
        "flips_mean_primary_delta": flips["mean_primary_delta"],
        "flips_primary_ci95": flips["primary_delta_interval"],
        "pipeline_change_requires_miguel_review": True,
        "laura_references": 0,
        "laura_source_reads": 0,
        "r160_report": parent["future_artifacts"]["r160_five_seed_report"],
        "flips_report": parent["future_artifacts"]["flips_five_seed_report"],
        "next_gate": "MIGUEL_REVIEWS_BOTH_FIVE_SEED_DECISIONS_BEFORE_FREEZING_THE_PIPELINE",
    }
    write_json(project_path(config["artifacts"]["final_handoff"]), handoff)
    config["status"] = COMPLETE
    config["sequence_execution_in_progress"] = False
    config["sequence_completed"] = True
    config["current_run"] = None
    config["final_result"] = handoff
    save_authorization(authorization_path, config)
    update_operational_state(COMPLETE, 6, None)
    state = read_json(STATE_PATH)
    state["current_candidate"]["five_seed_result"] = handoff
    state["current_candidate"]["next_gate"] = handoff["next_gate"]
    state["current_phase12_confirmation_gate"]["five_seed_result"] = handoff
    state["current_phase12_confirmation_gate"]["next_gate"] = handoff["next_gate"]
    state["current_review_gate"].update(
        {
            "formal_decision": f"R160 {r160['decision']} VS B00; FLIPS {flips['decision']} VS R160",
            "required_action": handoff["next_gate"],
            "status": COMPLETE,
        }
    )
    write_json(STATE_PATH, state)
    return handoff


def mark_failed(path: Path, config: dict[str, Any], error: Exception) -> None:
    completed = sum(row["status"] == "COMPLETE" for row in config.get("runs", []))
    current = config.get("current_run")
    config["status"] = FAILED
    config["scientific_training_authorized"] = False
    config["authorization_consumed"] = True
    config["sequence_execution_in_progress"] = False
    config["sequence_completed"] = False
    config["failure"] = {
        "error_type": type(error).__name__,
        "error_message": str(error),
        "completed_runs": completed,
        "current_run": current,
        "retry_authorized": False,
    }
    save_authorization(path, config)
    write_json(project_path(config["artifacts"]["failure_report"]), config["failure"])
    update_operational_state(FAILED, completed, current)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--stage", choices=("validate", "all"), default="validate")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    path = args.config.resolve()
    config, parent = load_authorization(path)
    if args.stage == "validate":
        result = validate_preflight(config, parent)
        logger.info("R160_FLIPS_FIVE_SEED_SCIENTIFIC_PREFLIGHT_BEGIN")
        logger.info(json.dumps(result, indent=2, sort_keys=True))
        logger.info("R160_FLIPS_FIVE_SEED_SCIENTIFIC_PREFLIGHT_END")
        return
    try:
        if config["status"] == AUTHORIZED:
            validate_preflight(config, parent)
            consume_authorization(path, config)
        else:
            require(config["status"] == IN_PROGRESS, "Sequence cannot continue from this state")
        for seed, condition in SEQUENCE:
            record = run_record(config, condition, seed)
            if record["status"] == "COMPLETE":
                require(sanitized_summary_path(parent, condition, seed).is_file(), "Completed run summary is missing")
                continue
            require(record["status"] == "PENDING", "Incomplete run cannot be retried")
            run_one(path, config, parent, condition, seed)
        handoff = aggregate_and_complete(path, config, parent)
    except Exception as exc:
        mark_failed(path, config, exc)
        raise
    logger.info("R160_FLIPS_FIVE_SEED_SCIENTIFIC_HANDOFF_BEGIN")
    logger.info(json.dumps(handoff, indent=2, sort_keys=True))
    logger.info("R160_FLIPS_FIVE_SEED_SCIENTIFIC_HANDOFF_END")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        logger.error("R160_FLIPS_FIVE_SEED_SCIENTIFIC_FAILURE_HANDOFF_BEGIN")
        logger.error(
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
        logger.error("R160_FLIPS_FIVE_SEED_SCIENTIFIC_FAILURE_HANDOFF_END")
        raise
