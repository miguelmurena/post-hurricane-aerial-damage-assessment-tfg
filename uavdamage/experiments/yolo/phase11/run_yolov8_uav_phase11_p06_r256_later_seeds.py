#!/usr/bin/env python3
"""Run the separately authorized R256 scientific seeds 29 and 43 in order."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from uavdamage._logging import get_logger
from uavdamage._paths import ROOT
from uavdamage.experiments.yolo import run_yolov8_uav_phase9_baseline as yolo_baseline
from uavdamage.experiments.yolo.phase11 import run_yolov8_uav_phase11_p06_r256_scientific as seed17_tools

logger = get_logger(__name__)

shared = yolo_baseline  # Historical module alias.


DEFAULT_CONFIG = ROOT / "configs/yolov8_uav_phase11_p06_r256.json"
STATE_PATH = ROOT / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json"
BASELINE_CONFIG = ROOT / "configs/yolov8_uav_phase9_baseline.json"
BASELINE_VARIABILITY = ROOT / "reports/yolov8_uav/Y8-UAV-REGISTRY-REPEAT-v1/baseline_variability.json"
CANDIDATE_ID = "Y8-UAV-P06-R256"
DATASET_VARIANT_ID = "Y8-UAV-R256"
AUTHORIZED_SEEDS = (29, 43)
ALL_PAIRED_SEEDS = (17, 29, 43)
EPOCHS = 30
PROJECTED_MINUTES_PER_RUN = 192.7345
SEED17_REQUIRED_REPORTS = {
    "summary.json": "80899da6cc820c07fdd5f6d933f5c5c04b618fb4ca15baeacd086007569cc5a7",
    "comparison_to_b00_seed17.json": "7fb13d055a8d027248881640d6992db398bd4657e68defb8de9715924bd808c6",
    "comparison_to_r160_seed17.json": "3c5006e7cac123d3b4fb078cafc3da32cb4382f9a99ef0e28877c2581a931a02",
}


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


def run_id(seed: int) -> str:
    return f"{CANDIDATE_ID}__resolution_256__seed{seed}"


def output_root(seed: int) -> Path:
    return ROOT / f"outputs/yolov8_uav/{CANDIDATE_ID}/{run_id(seed)}"


def report_root(seed: int) -> Path:
    return ROOT / f"reports/yolov8_uav/{CANDIDATE_ID}/seed{seed}"


def control_summary(control: str, seed: int) -> dict[str, Any]:
    root = ROOT / f"reports/yolov8_uav/{control}"
    path = root / ("summary.json" if seed == 17 else f"seed{seed}/summary.json")
    require(path.is_file(), f"Missing paired {control} seed-{seed} summary")
    payload = json.loads(path.read_text(encoding="utf-8"))
    require(payload["status"] == "COMPLETE", f"Paired {control} seed-{seed} is not complete")
    require(payload["training"]["seed"] == seed, f"Paired {control} seed changed")
    return payload


def validate_seed17_evidence() -> None:
    root = report_root(17)
    for name, expected in SEED17_REQUIRED_REPORTS.items():
        path = root / name
        require(path.is_file(), f"Missing seed-17 R256 evidence: {name}")
        require(sha256_file(path) == expected, f"Seed-17 R256 evidence changed: {name}")


def validate_existing_output_state(seed: int) -> None:
    require(not output_root(seed).exists(), f"R256 seed-{seed} output exists; repetition is not authorized")
    require(not (report_root(seed) / "summary.json").exists(), f"R256 seed-{seed} report exists")


def expected_gate(seed: int) -> tuple[str, list[int], str]:
    if seed == 29:
        return (
            "SCIENTIFIC_SEEDS_29_43_AUTHORIZED_SEED29_NOT_STARTED",
            [17],
            "P06_R256_SCIENTIFIC_SEEDS_29_43_AUTHORIZED_SEED29_NOT_STARTED_PARALLEL_M10_R160_RUNNING_ON_M2",
        )
    return (
        "SCIENTIFIC_SEED29_COMPLETE_SEED43_AUTHORIZED_NOT_STARTED",
        [17, 29],
        "P06_R256_SCIENTIFIC_SEED29_COMPLETE_SEED43_AUTHORIZED_NOT_STARTED_PARALLEL_M10_R160_RUNNING_ON_M2",
    )


def load_candidate(path: Path, seed: int) -> dict[str, Any]:
    require(seed in AUTHORIZED_SEEDS, f"Unauthorized R256 seed: {seed}")
    config = json.loads(path.read_text(encoding="utf-8"))
    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    status, completed, state_status = expected_gate(seed)
    require(config["candidate_id"] == CANDIDATE_ID, "Later-seed runner is restricted to R256")
    require(config["dataset_variant_id"] == DATASET_VARIANT_ID, "R256 dataset ID changed")
    require(config["control"] == "Y8-UAV-B00", "Registered R256 control changed")
    require(config["protocol_id"] == "Y8-UAV-PROTOCOL-v1", "Protocol changed")
    require(config["status"] == status, "R256 later-seed gate changed")
    require(config["completed_scientific_seeds"] == completed, "R256 seed order changed")
    require(config["variant"]["input_size"] == 256, "R256 input size changed")
    require(config["variant"]["context_margin_fraction"] == 0.0, "A margin entered R256")
    require(config["variant"]["geometry"] == "original_polygon_0pct", "R256 geometry changed")
    require(config["next_candidate_preparation_authorized"] is False, "Another candidate entered scope")
    authorization = config["later_seed_authorization"]
    require(authorization["approved_by"] == "Miguel", "Later-seed approver changed")
    require(authorization["approval_date"] == "2026-08-17", "Later-seed approval date changed")
    require(authorization["projection_minutes_per_run"] == PROJECTED_MINUTES_PER_RUN, "Projection changed")
    require(authorization["projected_total_minutes"] == 385.469, "Total projection changed")
    require(authorization["required_order"] == [29, 43], "Authorized seed order changed")
    require(authorization["repeat_authorized"] is False, "A repetition entered scope")
    require(authorization["other_candidate_authorized"] is False, "Another candidate entered scope")
    require(authorization["finalist_seeds_59_and_71_authorized"] is False, "Finalist seeds entered scope")
    require(authorization["final_event_access_authorized"] is False, "Final-event access entered scope")
    require(authorization["keep_allowed_after_three_seeds"] is False, "Three seeds could produce KEEP")
    key = f"seed_{seed}"
    require(authorization[key]["authorized"] is True, f"Seed {seed} is not authorized")
    require(authorization[key]["authorization_consumed"] is False, f"Seed {seed} authorization consumed")
    require(authorization[key]["completed"] is False, f"Seed {seed} is already complete")
    if seed == 43:
        require(authorization["seed_29"]["completed"] is True, "Seed 43 is blocked until seed 29 completes")
        require(authorization["seed_43"]["blocked_until_seed_29_complete"] is False, "Seed 43 block remains set")

    require(state["status"] == state_status, "Shared later-seed state changed")
    current = state["current_candidate"]
    require(current["logical_id"] == CANDIDATE_ID, "R256 is not current")
    require(current["later_seeds_authorized"] is True, "Shared state does not authorize later seeds")
    require(current["repeat_authorized"] is False, "Shared state authorizes repetition")
    state_auth = current["later_seed_authorization"]
    require(state_auth[key]["authorized"] is True, f"Shared state does not authorize seed {seed}")
    require(state_auth[key]["authorization_consumed"] is False, "Shared seed authorization consumed")
    require(state["next_candidate_locked_until_current_closure"] is True, "Next candidate is unlocked")
    require(state["next_candidate_locked_until_miguel_review"] is True, "Review lock is open")
    validate_seed17_evidence()
    control_summary("Y8-UAV-B00", seed)
    control_summary("Y8-UAV-R160", seed)
    validate_existing_output_state(seed)
    return config


def build_run_config(candidate: dict[str, Any], seed: int) -> dict[str, Any]:
    baseline = yolo_baseline.load_config(BASELINE_CONFIG)
    run = copy.deepcopy(baseline)
    run.pop("completion", None)
    expected = candidate["dataset"]["expected_counts"]
    identifier = run_id(seed)
    run.update(
        {
            "experiment_id": CANDIDATE_ID,
            "run_id": identifier,
            "phase": 11,
            "status": f"SCIENTIFIC_SEED{seed}_IN_PROGRESS",
            "dataset_id": candidate["dataset_variant_id"],
            "dataset_summary": candidate["dataset"]["dataset_summary"],
            "materialized_manifest": candidate["dataset"]["materialized_manifest"],
            "dataset_yaml": candidate["dataset"]["dataset_yaml"],
            "expected_dataset_sha256": candidate["dataset"]["expected_dataset_sha256"],
            "expected_effective_assignment_sha256": candidate["dataset"]["expected_effective_assignment_sha256"],
            "expected_materialized_manifest_sha256": candidate["dataset"]["expected_materialized_manifest_sha256"],
            "expected_counts": {
                "train": expected["train"],
                "validation": expected["validation"],
                "total": expected["total"],
                "sources": expected["sources"],
                "validation_source_class_cells": expected["validation_source_class_cells"],
            },
            "output_root": str(output_root(seed)),
            "sanitized_report_root": str(report_root(seed)),
            "phase11_screen": {
                "candidate_id": CANDIDATE_ID,
                "family": "UAV-P06",
                "primary_control": "Y8-UAV-B00",
                "secondary_control": "Y8-UAV-R160",
                "input_size": 256,
                "context_margin_fraction": 0.0,
                "seed": seed,
                "paired_seed_ladder": list(ALL_PAIRED_SEEDS),
                "keep_allowed": False,
                "repeat_authorized": False,
                "next_candidate_preparation_authorized": False,
            },
        }
    )
    run["training"]["imgsz"] = 256
    run["training"]["epochs"] = EPOCHS
    run["training"]["seed"] = seed
    run["training"]["run_name"] = identifier
    validate_run_config(run, baseline, seed)
    return run


def validate_run_config(run: dict[str, Any], baseline: dict[str, Any], seed: int) -> None:
    for key in ("weights", "environment", "evaluation", "final_event_seal", "protocol_id"):
        require(run[key] == baseline[key], f"B00 control changed: {key}")
    require(run["training"]["imgsz"] == 256, "Scientific input is not 256px")
    require(run["training"]["epochs"] == EPOCHS, "Scientific run must use 30 epochs")
    require(run["training"]["seed"] == seed, "Scientific seed changed")
    require(run["training"]["batch"] == 16, "Batch changed")
    require(run["training"]["workers"] == 0, "Worker policy changed")
    require(run["training"]["amp"] is False, "AMP changed")
    require(run["training"]["deterministic"] is True, "Determinism changed")
    require(run["training"]["patience"] == 0, "Early stopping entered science")
    require(run["training"]["save_period"] == 1, "Checkpoint schedule changed")
    require(yolo_baseline.augmentation_profile(run) is None, "A transform entered R256")
    require(yolo_baseline.training_uses_zero_augmentation(run), "Augmentation entered R256")
    require(run["phase11_screen"]["keep_allowed"] is False, "Three seeds could produce KEEP")


def validate_inputs(candidate: dict[str, Any], seed: int) -> dict[str, Any]:
    run = build_run_config(candidate, seed)
    rows, input_audit = yolo_baseline.validate_inputs(run)
    environment = yolo_baseline.environment_record(run)
    yolo_baseline.validate_environment(run, environment)
    require(input_audit["total"] == 3242, "Full R256 population was not selected")
    require(input_audit["counts"] == {"TRAIN": 2270, "VALIDATION": 972}, "Split changed")
    require(input_audit["zero_augmentation"] is True, "Augmentation entered science")
    require(input_audit["final_event_audit"]["sealed_references"] == 0, "Final event entered science")
    require(input_audit["source_data_reads_from_final_event"] == 0, "Final-event source was read")
    for row in rows:
        require(int(row["width"]) == 256 and int(row["height"]) == 256, "A row is not 256x256")
        require(row["variant_id"] == DATASET_VARIANT_ID, "A row belongs to another variant")
        require(row["geometry_variant"] == "original_polygon_0pct", "A row changed geometry")
        require(float(row["context_margin_fraction"]) == 0.0, "A row contains context margin")
    return {"run_config": run, "rows": rows, "input_audit": input_audit, "environment": environment}


def per_seed_decision(deltas: dict[str, Any], checks: dict[str, Any]) -> tuple[str, dict[str, bool], dict[str, bool]]:
    variability = json.loads(BASELINE_VARIABILITY.read_text(encoding="utf-8"))
    boundaries = variability["decision_boundaries"]
    boundary = boundaries["strong_improvement_equal_source_macro_f1_delta_strictly_greater_than"]
    strong = {
        "equal_source_delta_strictly_above_boundary": deltas["equal_source_macro_f1"] > boundary,
        "at_least_three_nonnegative_sources": sum(value >= 0.0 for value in deltas["source_macro_f1"].values())
        >= boundaries["minimum_nonnegative_source_count_for_strong_improvement"],
        "major_recall_drop_within_0p05": deltas["major_recall"] >= -boundaries["maximum_major_recall_drop"],
        "destroyed_recall_drop_within_0p05": deltas["destroyed_recall"] >= -boundaries["maximum_destroyed_recall_drop"],
        "all_scientific_checks_pass": all(checks.values()),
    }
    reject = {
        "equal_source_delta_strictly_below_negative_boundary": deltas["equal_source_macro_f1"] < -boundary,
        "major_recall_does_not_improve_by_0p05": deltas["major_recall"] < 0.05,
        "destroyed_recall_does_not_improve_by_0p05": deltas["destroyed_recall"] < 0.05,
        "dangerous_false_negatives_do_not_decrease": deltas["dangerous_false_negative_count"] >= 0,
        "all_scientific_checks_pass": all(checks.values()),
    }
    decision = (
        "NEEDS FULL DATA — STRONG IMPROVEMENT"
        if all(strong.values())
        else "REJECT"
        if all(reject.values())
        else "NEEDS FULL DATA — INCONCLUSIVE"
    )
    return decision, strong, reject


def compare_controls(summary: dict[str, Any], seed: int) -> tuple[dict[str, Any], dict[str, Any]]:
    candidate = seed17_tools.candidate_metrics(summary)
    b00 = seed17_tools.sanitized_metrics(control_summary("Y8-UAV-B00", seed))
    r160 = seed17_tools.sanitized_metrics(control_summary("Y8-UAV-R160", seed))
    b00_deltas = seed17_tools.metric_deltas(candidate, b00)
    r160_deltas = seed17_tools.metric_deltas(candidate, r160)
    decision, strong, reject = per_seed_decision(b00_deltas, summary["checks"])
    common = {
        "status": "PASS",
        "candidate_id": CANDIDATE_ID,
        "dataset_variant_id": DATASET_VARIANT_ID,
        "seed": seed,
        "input_size": 256,
        "context_margin_fraction": 0.0,
        "candidate_metrics": candidate,
        "selected_checkpoint": seed17_tools.filtered_checkpoint(summary),
        "scientific_checks": summary["checks"],
        "keep_allowed": False,
        "repeat_authorized": False,
        "finalist_seeds_59_and_71_authorized": False,
        "final_event": {"name": "Hurricane Laura", "references": 0, "source_reads": 0, "status": "SEALED"},
        "parallel_m10_r160_job_touched": False,
    }
    primary = copy.deepcopy(common)
    primary.update(
        {
            "control": "Y8-UAV-B00",
            "control_input_size": 96,
            "single_changed_variable": "input resolution 96 to 256 pixels",
            "decision": decision,
            "candidate_minus_control": b00_deltas,
            "strong_improvement_checks": strong,
            "large_deterioration_reject_checks": reject,
        }
    )
    secondary = copy.deepcopy(common)
    secondary.update(
        {
            "control": "Y8-UAV-R160",
            "control_input_size": 160,
            "single_changed_variable": "input resolution 160 to 256 pixels",
            "purpose": "secondary incremental-resolution reading",
            "candidate_minus_control": r160_deltas,
            "decision": "DESCRIPTIVE_ONLY_UNTIL_THREE_SEED_AGGREGATION",
        }
    )
    return primary, secondary


def mean(values: list[float | int]) -> float:
    return sum(float(value) for value in values) / len(values)


def aggregate_control(control: str) -> dict[str, Any]:
    reports = [
        json.loads(
            (
                report_root(seed) / f"comparison_to_{control.lower().replace('y8-uav-', '')}_seed{seed}.json"
            ).read_text(encoding="utf-8")
        )
        for seed in ALL_PAIRED_SEEDS
    ]
    scalar_keys = (
        "equal_source_macro_f1",
        "pooled_macro_f1",
        "pooled_weighted_f1",
        "balanced_accuracy",
        "building_coverage",
        "missed_building_rate",
        "combined_major_destroyed_recall",
        "major_recall",
        "destroyed_recall",
        "dangerous_false_negative_count",
        "ignore_aware_dice",
        "ignore_aware_foreground_mean_iou",
        "ignore_aware_mask_map50_95",
    )
    mean_deltas = {
        key: mean([report["candidate_minus_control"][key] for report in reports]) for key in scalar_keys
    }
    source_names = sorted(reports[0]["candidate_minus_control"]["source_macro_f1"])
    mean_deltas["source_macro_f1"] = {
        name: mean([report["candidate_minus_control"]["source_macro_f1"][name] for report in reports])
        for name in source_names
    }
    class_names = sorted(reports[0]["candidate_minus_control"]["class_recall"])
    mean_deltas["class_recall"] = {
        name: mean([report["candidate_minus_control"]["class_recall"][name] for report in reports])
        for name in class_names
    }
    mean_deltas["class_f1"] = {
        name: mean([report["candidate_minus_control"]["class_f1"][name] for report in reports])
        for name in class_names
    }
    per_seed = [
        {
            "seed": report["seed"],
            "equal_source_macro_f1_delta": report["candidate_minus_control"]["equal_source_macro_f1"],
            "major_recall_delta": report["candidate_minus_control"]["major_recall"],
            "destroyed_recall_delta": report["candidate_minus_control"]["destroyed_recall"],
            "dangerous_false_negative_delta": report["candidate_minus_control"][
                "dangerous_false_negative_count"
            ],
        }
        for report in reports
    ]
    wins = sum(row["equal_source_macro_f1_delta"] > 0.0 for row in per_seed)
    losses = sum(row["equal_source_macro_f1_delta"] < 0.0 for row in per_seed)
    ties = len(per_seed) - wins - losses
    return {
        "control": control,
        "seeds": list(ALL_PAIRED_SEEDS),
        "mean_candidate_minus_control": mean_deltas,
        "paired_seed_results": per_seed,
        "paired_seed_wins": wins,
        "paired_seed_losses": losses,
        "paired_seed_ties": ties,
        "mean_nonnegative_source_count": sum(value >= 0.0 for value in mean_deltas["source_macro_f1"].values()),
        "all_scientific_checks_pass": all(all(report["scientific_checks"].values()) for report in reports),
    }


def aggregate_three_seeds() -> dict[str, Any]:
    b00 = aggregate_control("Y8-UAV-B00")
    r160 = aggregate_control("Y8-UAV-R160")
    variability = json.loads(BASELINE_VARIABILITY.read_text(encoding="utf-8"))
    boundaries = variability["decision_boundaries"]
    deltas = b00["mean_candidate_minus_control"]
    strong = {
        "mean_equal_source_delta_above_boundary": deltas["equal_source_macro_f1"]
        > boundaries["strong_improvement_equal_source_macro_f1_delta_strictly_greater_than"],
        "at_least_three_nonnegative_mean_sources": b00["mean_nonnegative_source_count"]
        >= boundaries["minimum_nonnegative_source_count_for_strong_improvement"],
        "mean_major_recall_drop_within_0p05": deltas["major_recall"]
        >= -boundaries["maximum_major_recall_drop"],
        "mean_destroyed_recall_drop_within_0p05": deltas["destroyed_recall"]
        >= -boundaries["maximum_destroyed_recall_drop"],
        "wins_at_least_two_of_three_paired_seeds": b00["paired_seed_wins"] >= 2,
        "all_scientific_checks_pass": b00["all_scientific_checks_pass"],
    }
    reject = {
        "mean_equal_source_delta_below_negative_boundary": deltas["equal_source_macro_f1"]
        < boundaries["large_deterioration_equal_source_macro_f1_delta_strictly_less_than"],
        "mean_major_recall_does_not_improve_by_0p05": deltas["major_recall"] < 0.05,
        "mean_destroyed_recall_does_not_improve_by_0p05": deltas["destroyed_recall"] < 0.05,
        "mean_dangerous_false_negatives_do_not_decrease": deltas["dangerous_false_negative_count"] >= 0,
        "loses_at_least_two_of_three_paired_seeds": b00["paired_seed_losses"] >= 2,
        "all_scientific_checks_pass": b00["all_scientific_checks_pass"],
    }
    decision = (
        "NEEDS FULL DATA — STRONG IMPROVEMENT ELIGIBLE FOR FIVE-SEED CONFIRMATION"
        if all(strong.values())
        else "REJECT"
        if all(reject.values())
        else "NEEDS FULL DATA — INCONCLUSIVE"
    )
    r160_delta = r160["mean_candidate_minus_control"]["equal_source_macro_f1"]
    r160_reading = (
        "R256_PRIMARY_ADVANTAGE"
        if r160["paired_seed_wins"] >= 2 and r160_delta > 0.0
        else "R160_PRIMARY_ADVANTAGE"
        if r160["paired_seed_losses"] >= 2 and r160_delta < 0.0
        else "INCONCLUSIVE_INCREMENTAL_RESOLUTION_EFFECT"
    )
    result = {
        "status": "PASS",
        "candidate_id": CANDIDATE_ID,
        "seeds": list(ALL_PAIRED_SEEDS),
        "decision_against_registered_b00_control": decision,
        "keep_allowed": False,
        "five_seed_confirmation_completed": False,
        "comparison_to_b00": b00,
        "comparison_to_r160": r160,
        "r160_incremental_reading": r160_reading,
        "strong_improvement_checks": strong,
        "large_deterioration_reject_checks": reject,
        "final_event": {"name": "Hurricane Laura", "references": 0, "source_reads": 0, "status": "SEALED"},
        "parallel_m10_r160_job_touched": False,
        "next_gate": "MIGUEL_REVIEWS_THREE_SEED_R256_BEFORE_ANY_FIVE_SEED_CONFIRMATION_OR_OTHER_CANDIDATE",
    }
    path = ROOT / f"reports/yolov8_uav/{CANDIDATE_ID}/three_seed_comparison.json"
    yolo_baseline.write_json(path, result)
    result["report"] = path.relative_to(ROOT).as_posix()
    result["report_sha256"] = sha256_file(path)
    return result


def write_state(status: str, seed: int, consumed: bool, completed: bool, result: dict[str, Any] | None = None) -> None:
    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    current = state["current_candidate"]
    auth = current["later_seed_authorization"][f"seed_{seed}"]
    auth["authorization_consumed"] = consumed
    auth["completed"] = completed
    state["status"] = status
    if result is not None:
        current.setdefault("later_seed_results", {})[str(seed)] = result
    if completed:
        current["completed_scientific_seeds"] = sorted(
            set(current.get("completed_scientific_seeds", [17]) + [seed])
        )
    if seed == 29 and completed:
        current["later_seed_authorization"]["seed_43"]["blocked_until_seed_29_complete"] = False
        current["next_gate"] = "RUN_SEED43_ZERO_EPOCH_PREFLIGHT_THEN_EXACTLY_ONE_SEED43_SCIENTIFIC_RUN"
        state["family_p06_row_inventory"][CANDIDATE_ID] = (
            "SCIENTIFIC_SEED29_COMPLETE_SEED43_AUTHORIZED_NOT_STARTED"
        )
    if seed == 43 and completed:
        current["next_gate"] = "MIGUEL_REVIEWS_THREE_SEED_R256_BEFORE_ANY_FIVE_SEED_CONFIRMATION_OR_OTHER_CANDIDATE"
        state["family_p06_row_inventory"][CANDIDATE_ID] = (
            "THREE_SCIENTIFIC_SEEDS_COMPLETE_WAITING_MIGUEL_REVIEW"
        )
    STATE_PATH.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")


def consume_authorization(config_path: Path, candidate: dict[str, Any], seed: int) -> None:
    candidate["later_seed_authorization"][f"seed_{seed}"]["authorization_consumed"] = True
    candidate["status"] = f"SCIENTIFIC_SEED{seed}_IN_PROGRESS_AUTHORIZATION_CONSUMED"
    config_path.write_text(json.dumps(candidate, indent=2) + "\n", encoding="utf-8")
    write_state(
        f"P06_R256_SCIENTIFIC_SEED{seed}_IN_PROGRESS_AUTHORIZATION_CONSUMED_PARALLEL_M10_R160_RUNNING_ON_M2",
        seed,
        consumed=True,
        completed=False,
    )


def complete_seed(config_path: Path, candidate: dict[str, Any], seed: int, result: dict[str, Any]) -> None:
    auth = candidate["later_seed_authorization"][f"seed_{seed}"]
    auth["authorization_consumed"] = True
    auth["completed"] = True
    completed = sorted(set(candidate["completed_scientific_seeds"] + [seed]))
    candidate["completed_scientific_seeds"] = completed
    candidate.setdefault("later_seed_results", {})[str(seed)] = result
    if seed == 29:
        candidate["later_seed_authorization"]["seed_43"]["blocked_until_seed_29_complete"] = False
        candidate["status"] = "SCIENTIFIC_SEED29_COMPLETE_SEED43_AUTHORIZED_NOT_STARTED"
        state_status = (
            "P06_R256_SCIENTIFIC_SEED29_COMPLETE_SEED43_AUTHORIZED_NOT_STARTED_PARALLEL_M10_R160_RUNNING_ON_M2"
        )
    else:
        candidate["status"] = "THREE_SCIENTIFIC_SEEDS_COMPLETE_WAITING_MIGUEL_REVIEW"
        state_status = (
            "P06_R256_THREE_SCIENTIFIC_SEEDS_COMPLETE_WAITING_MIGUEL_REVIEW_PARALLEL_M10_R160_RUNNING_ON_M2"
        )
    config_path.write_text(json.dumps(candidate, indent=2) + "\n", encoding="utf-8")
    write_state(state_status, seed, consumed=True, completed=True, result=result)


def run_seed(config_path: Path, candidate: dict[str, Any], seed: int) -> dict[str, Any]:
    validated = validate_inputs(candidate, seed)
    run = validated["run_config"]
    rows = validated["rows"]
    input_audit = validated["input_audit"]
    environment = validated["environment"]
    consume_authorization(config_path, candidate, seed)
    root = output_root(seed)
    root.mkdir(parents=True)
    yolo_baseline.write_json(root / "authorization_snapshot.json", candidate["later_seed_authorization"])
    yolo_baseline.write_json(root / "input_audit.json", input_audit)
    yolo_baseline.write_json(root / "resolved_scientific_config.json", run)
    yolo_baseline.write_json(root / "environment.json", environment)
    training = yolo_baseline.run_training(run, root, input_audit)
    summary = yolo_baseline.run_evaluation(run, root, rows, input_audit, training)
    summary["phase11_screen"] = copy.deepcopy(run["phase11_screen"])
    yolo_baseline.write_json(root / "summary.json", summary)
    yolo_baseline.write_json(report_root(seed) / "summary.json", yolo_baseline.sanitized_summary(summary))
    primary, secondary = compare_controls(summary, seed)
    primary_path = report_root(seed) / f"comparison_to_b00_seed{seed}.json"
    secondary_path = report_root(seed) / f"comparison_to_r160_seed{seed}.json"
    yolo_baseline.write_json(root / primary_path.name, primary)
    yolo_baseline.write_json(root / secondary_path.name, secondary)
    yolo_baseline.write_json(primary_path, primary)
    yolo_baseline.write_json(secondary_path, secondary)
    result = {
        "status": "PASS",
        "candidate_id": CANDIDATE_ID,
        "seed": seed,
        "scientific_epochs_completed": training["epochs_completed"],
        "decision_vs_b00": primary["decision"],
        "keep_allowed": False,
        "selected_epoch": primary["selected_checkpoint"]["epoch"],
        "selected_confidence_threshold": primary["selected_checkpoint"]["confidence_threshold"],
        "equal_source_macro_f1_delta_vs_b00": primary["candidate_minus_control"]["equal_source_macro_f1"],
        "equal_source_macro_f1_delta_vs_r160": secondary["candidate_minus_control"]["equal_source_macro_f1"],
        "combined_severe_recall_delta_vs_r160": secondary["candidate_minus_control"][
            "combined_major_destroyed_recall"
        ],
        "dangerous_false_negative_delta_vs_r160": secondary["candidate_minus_control"][
            "dangerous_false_negative_count"
        ],
        "all_scientific_checks_pass": all(summary["checks"].values()),
        "authorization_consumed": True,
        "repeat_authorized": False,
        "parallel_m10_r160_job_touched": False,
        "laura_references": 0,
        "laura_source_reads": 0,
        "summary_report": (report_root(seed) / "summary.json").relative_to(ROOT).as_posix(),
        "summary_report_sha256": sha256_file(report_root(seed) / "summary.json"),
        "primary_comparison_report": primary_path.relative_to(ROOT).as_posix(),
        "primary_comparison_report_sha256": sha256_file(primary_path),
        "secondary_comparison_report": secondary_path.relative_to(ROOT).as_posix(),
        "secondary_comparison_report_sha256": sha256_file(secondary_path),
        "next_gate": (
            "RUN_SEED43_AFTER_CONFIRMING_THIS_SEED29_HANDOFF_PASS"
            if seed == 29
            else "MIGUEL_REVIEWS_THREE_SEED_R256_BEFORE_ANY_FIVE_SEED_CONFIRMATION_OR_OTHER_CANDIDATE"
        ),
    }
    if seed == 43:
        aggregate = aggregate_three_seeds()
        result["three_seed_comparison"] = aggregate
    complete_seed(config_path, candidate, seed, result)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--seed", type=int, required=True, choices=AUTHORIZED_SEEDS)
    parser.add_argument("--stage", choices=("validate", "all"), default="validate")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    candidate = load_candidate(args.config, args.seed)
    if args.stage == "validate":
        validated = validate_inputs(candidate, args.seed)
        result = {
            "status": "PASS",
            "candidate_id": CANDIDATE_ID,
            "seed_authorized": args.seed,
            "scientific_epochs_authorized": EPOCHS,
            "samples": validated["input_audit"]["total"],
            "train": validated["input_audit"]["counts"]["TRAIN"],
            "validation": validated["input_audit"]["counts"]["VALIDATION"],
            "input_size": 256,
            "context_margin_fraction": 0.0,
            "epochs_started": 0,
            "model_loaded": False,
            "repeat_authorized": False,
            "other_candidate_authorized": False,
            "parallel_m10_r160_job_touched": False,
            "laura_references": 0,
            "laura_source_reads": 0,
            "next_gate": f"RUN_EXACTLY_ONCE_SEED_{args.seed}_WITH_STAGE_ALL",
        }
        logger.info("R256_LATER_SEED_PREFLIGHT_BEGIN")
        logger.info(json.dumps(result, indent=2, sort_keys=True))
        logger.info("R256_LATER_SEED_PREFLIGHT_END")
        return
    result = run_seed(args.config, candidate, args.seed)
    logger.info("R256_LATER_SEED_SCIENTIFIC_HANDOFF_BEGIN")
    logger.info(json.dumps(result, indent=2, sort_keys=True))
    logger.info("R256_LATER_SEED_SCIENTIFIC_HANDOFF_END")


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
        logger.error("R256_LATER_SEED_SCIENTIFIC_FAILURE_HANDOFF_BEGIN")
        logger.error(json.dumps(failure, indent=2, sort_keys=True))
        logger.error("R256_LATER_SEED_SCIENTIFIC_FAILURE_HANDOFF_END")
        raise
