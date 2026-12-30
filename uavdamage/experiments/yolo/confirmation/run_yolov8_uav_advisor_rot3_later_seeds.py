#!/usr/bin/env python3
"""Run the separately authorized paired ROT3 seeds 29 and 43 in order."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

from uavdamage._logging import get_logger
from uavdamage._paths import ROOT
from uavdamage.experiments.yolo.confirmation import run_yolov8_uav_advisor_rot3_scientific as seed17_tools
from uavdamage.experiments.yolo import run_yolov8_uav_phase9_baseline as yolo_baseline
from uavdamage.experiments.yolo.run_yolov8_uav_overnight_r160 import compare_to_r160, summary_for_comparison
from uavdamage.experiments.yolo.confirmation.yolov8_uav_advisor_augmentations import PROTOCOL_VERSION, validate_profile

logger = get_logger(__name__)

shared = yolo_baseline  # Historical module alias.


DEFAULT_CONFIG = ROOT / "configs/yolov8_uav_advisor_rot3_later_seeds.json"
STATE_PATH = ROOT / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json"
CANDIDATE_ID = "Y8-UAV-A01-ROT3-R160"
AUTHORIZED_SEEDS = (29, 43)
ALL_PAIRED_SEEDS = (17, 29, 43)
EPOCHS = 30


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    seed17_tools.write_json(path, payload)


def sha256_file(path: Path) -> str:
    return seed17_tools.sha256_file(path)


def seed_paths(candidate: dict[str, Any], seed: int) -> tuple[Path, Path, Path]:
    record = candidate["seeds"][str(seed)]
    return (
        project_path(record["output_root"]),
        project_path(record["report_root"]),
        project_path(record["failure_report"]),
    )


def expected_gate(seed: int) -> tuple[str, list[int], str]:
    if seed == 29:
        return (
            "SCIENTIFIC_SEEDS_29_43_AUTHORIZED_SEED29_NOT_STARTED",
            [17],
            "ADVISOR_ROT3_SCIENTIFIC_SEEDS_29_43_AUTHORIZED_SEED29_NOT_STARTED",
        )
    return (
        "SCIENTIFIC_SEED29_COMPLETE_SEED43_AUTHORIZED_NOT_STARTED",
        [17, 29],
        "ADVISOR_ROT3_SCIENTIFIC_SEED29_COMPLETE_SEED43_AUTHORIZED_NOT_STARTED",
    )


def validate_frozen_evidence(candidate: dict[str, Any], seed: int) -> None:
    evidence = candidate["base_seed17_evidence"]
    for name in ("config", "summary", "comparison"):
        path = project_path(evidence[name])
        require(path.is_file(), f"Missing frozen ROT3 seed-17 {name}")
        require(sha256_file(path) == evidence[f"{name}_sha256"], f"ROT3 seed-17 {name} changed")
    seed17_config = read_json(project_path(evidence["config"]))
    require(seed17_config["status"] == "SCIENTIFIC_SEED17_COMPLETE_WAITING_MIGUEL_REVIEW", "Seed 17 is not complete")
    require(seed17_config["completed_scientific_seeds"] == [17], "Seed-17 record changed")

    gate = candidate["decision_gates"]
    gate_path = project_path(gate["source"])
    require(gate_path.is_file(), "Frozen decision-gate evidence is missing")
    require(sha256_file(gate_path) == gate["expected_source_sha256"], "Decision-gate evidence changed")

    control = candidate["controls"][str(seed)]
    control_path = project_path(control["summary"])
    require(control_path.is_file(), f"Missing paired R160 seed-{seed} control")
    require(sha256_file(control_path) == control["summary_sha256"], f"R160 seed-{seed} control changed")
    control_summary = read_json(control_path)
    require(control_summary["status"] == "COMPLETE", f"R160 seed-{seed} control is incomplete")
    require(control_summary["experiment_id"] == "Y8-UAV-R160", "Paired control ID changed")
    require(control_summary["training"]["seed"] == seed, "Paired control seed changed")

    if seed == 43:
        prior = candidate.get("seed_29_result")
        require(isinstance(prior, dict) and prior.get("status") == "PASS", "Seed 43 is blocked until seed 29 passes")
        for name in ("summary_report", "comparison_report"):
            path = project_path(prior[name])
            require(path.is_file(), f"Missing seed-29 prerequisite: {name}")
            require(sha256_file(path) == prior[f"{name}_sha256"], f"Seed-29 prerequisite changed: {name}")


def validate_existing_output_state(candidate: dict[str, Any], seed: int) -> None:
    output_root, report_root, failure_report = seed_paths(candidate, seed)
    require(not output_root.exists(), f"ROT3 seed-{seed} output exists; repetition is not authorized")
    require(not (report_root / "summary.json").exists(), f"ROT3 seed-{seed} summary already exists")
    require(
        not (report_root / f"comparison_to_r160_seed{seed}.json").exists(),
        f"ROT3 seed-{seed} comparison already exists",
    )
    require(not failure_report.exists(), f"A previous seed-{seed} attempt consumed authorization")


def load_candidate(path: Path, seed: int) -> dict[str, Any]:
    require(seed in AUTHORIZED_SEEDS, f"Unauthorized ROT3 seed: {seed}")
    candidate = read_json(path)
    config_status, completed, state_status = expected_gate(seed)
    require(seed17_tools.active_branch() == "miguel/uav-preprocessing", "Wrong active Git branch")
    require(candidate["candidate_id"] == CANDIDATE_ID, "Later-seed runner is restricted to ROT3")
    require(candidate["protocol_id"] == "Y8-UAV-PROTOCOL-v1", "Protocol changed")
    require(candidate["transform_protocol_version"] == PROTOCOL_VERSION, "Transform protocol changed")
    require(candidate["status"] == config_status, "ROT3 later-seed gate changed")
    require(candidate["completed_scientific_seeds"] == completed, "ROT3 seed order changed")
    authorization = candidate["authorization"]
    require(authorization["approved_by"] == "Miguel", "Later-seed approver changed")
    require(authorization["approval_date"] == "2026-08-24", "Later-seed approval date changed")
    require(authorization["required_order"] == [29, 43], "Authorized seed order changed")
    require(authorization["epochs_per_seed"] == EPOCHS, "Epoch count changed")
    require(
        authorization["device"] == "cpu" and authorization["input_size"] == 160, "Device or input size changed"
    )
    require(authorization["batch"] == 16, "Batch changed")
    require(
        authorization["train_samples"] == 2270 and authorization["validation_samples"] == 972,
        "Frozen population changed",
    )
    for key in (
        "repeat_authorized",
        "other_seed_authorized",
        "other_candidate_authorized",
        "final_event_access_authorized",
        "five_seed_confirmation_authorized",
        "keep_allowed_after_three_seeds",
    ):
        require(authorization[key] is False, f"Authorization scope changed: {key}")
    record = candidate["seeds"][str(seed)]
    require(record["authorized"] is True, f"Seed {seed} is not authorized")
    require(record["authorization_consumed"] is False, f"Seed {seed} authorization was consumed")
    require(record["completed"] is False, f"Seed {seed} is already complete")
    require(record["blocked_until_prior_seed_pass"] is False, f"Seed {seed} is still blocked")

    state = read_json(STATE_PATH)
    current = state["current_candidate"]
    require(state["status"] == state_status, "Shared ROT3 later-seed state changed")
    require(current["logical_id"] == CANDIDATE_ID, "ROT3 is not current")
    require(current["config"] == path.relative_to(ROOT).as_posix(), "Shared ROT3 config changed")
    require(current["allowed_scientific_seed"] == seed, "Shared authorized seed changed")
    require(current["completed_scientific_seeds"] == completed, "Shared seed order changed")
    state_record = current["later_seed_authorization"][f"seed_{seed}"]
    require(state_record["authorized"] is True, f"Shared state does not authorize seed {seed}")
    require(state_record["authorization_consumed"] is False, "Shared seed authorization was consumed")
    require(state_record["completed"] is False, "Shared state says seed is complete")
    require(state_record["blocked_until_prior_seed_pass"] is False, "Shared seed block remains set")
    require(current["repeat_authorized"] is False, "Shared state authorizes a repeat")
    require(current["final_event_access_authorized"] is False, "Shared state authorizes Laura access")
    require(state["next_candidate_locked_until_current_closure"] is True, "Another candidate is unlocked")
    require(state["next_candidate_locked_until_miguel_review"] is True, "Owner review lock is missing")
    validate_frozen_evidence(candidate, seed)
    validate_existing_output_state(candidate, seed)
    return candidate


def load_seed43_postprocessing_recovery(path: Path) -> dict[str, Any]:
    """Validate a completed seed-43 run after the registered aggregation failed."""
    candidate = read_json(path)
    require(seed17_tools.active_branch() == "miguel/uav-preprocessing", "Wrong active Git branch")
    require(candidate["candidate_id"] == CANDIDATE_ID, "Recovery is restricted to ROT3")
    require(
        candidate["status"]
        == "SCIENTIFIC_SEED43_ATTEMPT_FAILED_AUTHORIZATION_CONSUMED",
        "Seed-43 recovery gate changed",
    )
    require(candidate["completed_scientific_seeds"] == [17, 29], "Recovery seed order changed")
    record = candidate["seeds"]["43"]
    require(record["authorized"] is True, "Seed 43 was not owner-authorized")
    require(record["authorization_consumed"] is True, "Seed-43 authorization was not consumed")
    require(record["completed"] is False, "Seed 43 is already recorded complete")
    failure = candidate.get("seed_43_failure", {})
    require(failure.get("status") == "FAILED_AUTHORIZATION_CONSUMED", "Seed-43 failure record is missing")
    require(failure.get("error_type") == "KeyError", "Recovery is not for this failure type")
    require(failure.get("error_message") == "'delta'", "Recovery is not for this failure message")
    require(failure.get("rerun_authorized") is False, "Recovery must not authorize retraining")
    failure_path = project_path(record["failure_report"])
    require(failure_path.is_file(), "Seed-43 failure report is missing")
    require(read_json(failure_path) == failure, "Seed-43 failure evidence changed")

    state = read_json(STATE_PATH)
    require(
        state["status"]
        == "ADVISOR_ROT3_SCIENTIFIC_SEED43_ATTEMPT_FAILED_AUTHORIZATION_CONSUMED",
        "Shared recovery state changed",
    )
    current = state["current_candidate"]
    require(current["logical_id"] == CANDIDATE_ID, "ROT3 is not current")
    require(current["allowed_scientific_seed"] == 43, "Shared recovery seed changed")
    require(current["scientific_training_authorized"] is False, "Recovery unlocked training")
    require(current["scientific_authorization_consumed"] is True, "Shared authorization changed")
    require(current["scientific_training_completed"] is False, "Shared completion gate changed")
    require(current["next_gate"] == "RETURN_FAILURE_TO_MIGUEL_DO_NOT_RERUN", "Recovery gate changed")

    validate_frozen_evidence(candidate, 43)
    output_root, report_root, _ = seed_paths(candidate, 43)
    summary_path = report_root / "summary.json"
    comparison_path = report_root / "comparison_to_r160_seed43.json"
    require(output_root.is_dir(), "Completed seed-43 output root is missing")
    require(summary_path.is_file(), "Completed seed-43 summary is missing")
    require(comparison_path.is_file(), "Completed seed-43 comparison is missing")
    require(
        yolo_baseline.sanitized_summary(read_json(output_root / "summary.json"))
        == read_json(summary_path),
        "Seed-43 output does not reproduce the sanitized summary",
    )
    require(
        sha256_file(output_root / "comparison_to_r160_seed43.json")
        == sha256_file(comparison_path),
        "Seed-43 output and comparison differ",
    )
    summary = read_json(summary_path)
    comparison = read_json(comparison_path)
    require(summary["status"] == "COMPLETE", "Seed-43 evaluation is incomplete")
    require(all(summary["checks"].values()), "A seed-43 scientific check failed")
    require(summary["training"]["epochs"] == EPOCHS, "Seed-43 epoch count changed")
    require(summary["training"]["epoch_checkpoint_count"] == EPOCHS, "Seed-43 checkpoint count changed")
    require(summary["training"]["seed"] == 43, "Seed-43 training seed changed")
    require(comparison["status"] == "PASS" and comparison["seed"] == 43, "Seed-43 comparison changed")
    require(comparison["final_event"]["references"] == 0, "Laura entered seed-43 comparison")
    require(comparison["final_event"]["source_reads"] == 0, "Laura data entered seed-43 comparison")
    require(
        not (ROOT / f"reports/yolov8_uav/{CANDIDATE_ID}/three_seed_comparison.json").exists(),
        "Three-seed report already exists; do not overwrite it",
    )
    return candidate


def runtime_candidate(candidate: dict[str, Any], seed: int) -> dict[str, Any]:
    base = read_json(project_path(candidate["base_seed17_evidence"]["config"]))
    output_root, report_root, failure_report = seed_paths(candidate, seed)
    result = copy.deepcopy(base)
    result.update(
        {
            "allowed_scientific_seed": seed,
            "artifacts": {
                "failure_report": failure_report.relative_to(ROOT).as_posix(),
                "output_root": output_root.relative_to(ROOT).as_posix(),
                "report_root": report_root.relative_to(ROOT).as_posix(),
            },
            "completed_scientific_seeds": list(candidate["completed_scientific_seeds"]),
            "control": {
                "expected_summary_sha256": candidate["controls"][str(seed)]["summary_sha256"],
                "experiment_id": "Y8-UAV-R160",
                "reuse_without_retraining": True,
                "summary": candidate["controls"][str(seed)]["summary"],
            },
            "later_seed_authorized": True,
            "scientific_authorization_consumed": False,
            "scientific_training_authorized": True,
            "scientific_training_completed": False,
            "status": f"SCIENTIFIC_RUN_SEED{seed}_AUTHORIZED_NOT_STARTED",
        }
    )
    result.pop("scientific_result", None)
    result.pop("scientific_decision", None)
    result["profile"]["seed"] = seed
    result["scientific_authorization"].update(
        {
            "approval_date": "2026-08-24",
            "seed": seed,
            "scope": candidate["authorization"]["scope"],
        }
    )
    validate_profile(result["profile"])
    return result


def validate_only(candidate: dict[str, Any], seed: int) -> dict[str, Any]:
    runtime = runtime_candidate(candidate, seed)
    run = seed17_tools.build_run_config(runtime)
    rows, input_audit = yolo_baseline.validate_inputs(run)
    environment = yolo_baseline.environment_record(run)
    yolo_baseline.validate_environment(run, environment)
    require(len(rows) == 3242, "Full R160 population was not selected")
    require(input_audit["counts"] == {"TRAIN": 2270, "VALIDATION": 972}, "Split changed")
    require(input_audit["final_event_audit"]["sealed_references"] == 0, "Laura entered science")
    require(input_audit["source_data_reads_from_final_event"] == 0, "Laura source data were read")
    return {"runtime": runtime, "run_config": run, "rows": rows, "input_audit": input_audit, "environment": environment}


def update_state(
    candidate_path: Path,
    candidate: dict[str, Any],
    seed: int,
    *,
    consumed: bool,
    completed: bool,
    result: dict[str, Any] | None = None,
    failed: bool = False,
) -> None:
    state = read_json(STATE_PATH)
    current = state["current_candidate"]
    gate = state["current_advisor_preparation_gate"]
    seed_key = f"seed_{seed}"
    for target in (current, gate):
        target.setdefault("later_seed_authorization", {})[seed_key]["authorization_consumed"] = consumed
        target["later_seed_authorization"][seed_key]["completed"] = completed
        target["scientific_training_authorized"] = not consumed
        target["scientific_authorization_consumed"] = consumed
        target["scientific_training_completed"] = completed
        if result is not None:
            target.setdefault("scientific_results_by_seed", {})[str(seed)] = result
            target["scientific_result"] = result
    if failed:
        status = f"ADVISOR_ROT3_SCIENTIFIC_SEED{seed}_ATTEMPT_FAILED_AUTHORIZATION_CONSUMED"
        current["next_gate"] = "RETURN_FAILURE_TO_MIGUEL_DO_NOT_RERUN"
        gate["required_actions"] = ["RETURN_FAILURE_TO_MIGUEL_DO_NOT_RERUN"]
    elif consumed and not completed:
        status = f"ADVISOR_ROT3_SCIENTIFIC_SEED{seed}_IN_PROGRESS_AUTHORIZATION_CONSUMED"
    elif seed == 29 and completed:
        status = "ADVISOR_ROT3_SCIENTIFIC_SEED29_COMPLETE_SEED43_AUTHORIZED_NOT_STARTED"
        for target in (current, gate):
            target["allowed_scientific_seed"] = 43
            target["completed_scientific_seeds"] = [17, 29]
            target["config"] = candidate_path.relative_to(ROOT).as_posix()
            target["scientific_training_authorized"] = True
            target["scientific_authorization_consumed"] = False
            target["scientific_training_completed"] = False
            target["later_seed_authorization"]["seed_43"]["blocked_until_prior_seed_pass"] = False
        current["next_gate"] = "RUN_ROT3_SEED43_AFTER_CONFIRMING_SEED29_HANDOFF_PASS"
        gate["required_actions"] = ["RUN_ROT3_SEED43_AFTER_CONFIRMING_SEED29_HANDOFF_PASS"]
    else:
        status = "ADVISOR_ROT3_THREE_SCIENTIFIC_SEEDS_COMPLETE_WAITING_MIGUEL_REVIEW"
        for target in (current, gate):
            target["completed_scientific_seeds"] = [17, 29, 43]
            target["scientific_training_authorized"] = False
            target["scientific_authorization_consumed"] = True
            target["scientific_training_completed"] = True
        current["next_gate"] = (
            "MIGUEL_REVIEWS_ROT3_THREE_SEED_SCREEN_BEFORE_ANY_FIVE_SEED_CONFIRMATION_OR_OTHER_CANDIDATE"
        )
        gate["required_actions"] = [current["next_gate"]]
        if result and "three_seed_comparison" in result:
            screen = result["three_seed_comparison"]
            current["three_seed_screen"] = screen
            current["scientific_decision"] = screen["scientific_decision"]
            gate["scientific_decision"] = screen["scientific_decision"]
        review_gate = state["current_review_gate"]
        review_gate["additional_seed_authorized"] = False
        review_gate["formal_decision"] = result["three_seed_comparison"]["scientific_decision"]
        review_gate["keep_allowed"] = False
        review_gate["required_action"] = current["next_gate"]
        review_gate["status"] = "ROT3_THREE_SEED_SCREEN_COMPLETE_WAITING_MIGUEL_REVIEW"
    state["status"] = status
    current["status"] = status.replace("ADVISOR_ROT3_", "")
    gate["status"] = status.replace("ADVISOR_ROT3_", "")
    write_json(STATE_PATH, state)


def consume_authorization(candidate_path: Path, candidate: dict[str, Any], seed: int) -> None:
    record = candidate["seeds"][str(seed)]
    record["authorization_consumed"] = True
    candidate["status"] = f"SCIENTIFIC_SEED{seed}_IN_PROGRESS_AUTHORIZATION_CONSUMED"
    write_json(candidate_path, candidate)
    update_state(candidate_path, candidate, seed, consumed=True, completed=False)


def mean(values: list[float | int]) -> float:
    return sum(float(value) for value in values) / len(values)


def mean_metric(reports: list[dict[str, Any]], path: tuple[str, ...]) -> dict[str, float]:
    def value(report: dict[str, Any], leaf: str) -> float:
        node: Any = report
        for key in path:
            node = node[key]
        return float(node[leaf])
    candidate = mean([value(report, "candidate") for report in reports])
    control = mean([value(report, "control") for report in reports])
    return {"candidate": candidate, "control": control, "delta": candidate - control}


def aggregate_three_seeds(candidate: dict[str, Any], *, write_report: bool = True) -> dict[str, Any]:
    comparison_paths = [
        project_path(candidate["base_seed17_evidence"]["comparison"]),
        seed_paths(candidate, 29)[1] / "comparison_to_r160_seed29.json",
        seed_paths(candidate, 43)[1] / "comparison_to_r160_seed43.json",
    ]
    reports = [read_json(path) for path in comparison_paths]
    require(
        [report["seed"] for report in reports] == list(ALL_PAIRED_SEEDS), "Three-seed comparison order changed"
    )
    summary_paths = [
        project_path(candidate["base_seed17_evidence"]["summary"]),
        seed_paths(candidate, 29)[1] / "summary.json",
        seed_paths(candidate, 43)[1] / "summary.json",
    ]
    summaries = [read_json(path) for path in summary_paths]
    all_checks = all(all(summary["checks"].values()) for summary in summaries)
    scalar_names = (
        "equal_source_macro_f1",
        "pooled_macro_f1",
        "pooled_weighted_f1",
        "pooled_balanced_accuracy",
        "dangerous_false_negative_count",
    )
    classification = {name: mean_metric(reports, (name,)) for name in scalar_names[:-1]}
    dangerous = mean_metric(reports, ("dangerous_false_negative_count",))
    class_names = sorted(reports[0]["class_metrics"])
    class_metrics = {
        name: {
            metric: mean_metric(reports, ("class_metrics", name, metric))
            for metric in ("precision", "recall", "f1")
        }
        for name in class_names
    }
    source_names = sorted(reports[0]["source_macro_f1"])
    source_metrics = {name: mean_metric(reports, ("source_macro_f1", name)) for name in source_names}
    segmentation_names = sorted(reports[0]["segmentation"])
    segmentation = {name: mean_metric(reports, ("segmentation", name)) for name in segmentation_names}
    paired = [
        {
            "seed": report["seed"],
            "equal_source_macro_f1_delta": report["equal_source_macro_f1"]["delta"],
            "major_recall_delta": report["class_metrics"]["major damage"]["recall"]["delta"],
            "destroyed_recall_delta": report["class_metrics"]["destroyed"]["recall"]["delta"],
            "dangerous_false_negative_delta": (
                report["dangerous_false_negative_count"]["candidate"]
                - report["dangerous_false_negative_count"]["control"]
            ),
            "isolated_scientific_decision": report["scientific_decision"],
            "comparison_report": path.relative_to(ROOT).as_posix(),
            "comparison_report_sha256": sha256_file(path),
        }
        for report, path in zip(reports, comparison_paths)
    ]
    wins = sum(row["equal_source_macro_f1_delta"] > 0.0 for row in paired)
    losses = sum(row["equal_source_macro_f1_delta"] < 0.0 for row in paired)
    nonnegative_sources = sum(metric["delta"] >= 0.0 for metric in source_metrics.values())
    gates = candidate["decision_gates"]
    major_delta = class_metrics["major damage"]["recall"]["delta"]
    destroyed_delta = class_metrics["destroyed"]["recall"]["delta"]
    primary_delta = classification["equal_source_macro_f1"]["delta"]
    strong = {
        "mean_equal_source_delta_above_boundary": primary_delta
        > gates["strong_improvement_delta_strictly_greater_than"],
        "at_least_three_nonnegative_mean_sources": nonnegative_sources
        >= gates["minimum_nonnegative_source_count"],
        "mean_major_recall_drop_within_0p05": major_delta >= -gates["maximum_major_recall_drop"],
        "mean_destroyed_recall_drop_within_0p05": destroyed_delta >= -gates["maximum_destroyed_recall_drop"],
        "wins_at_least_two_of_three_paired_seeds": wins >= gates["wins_required"],
        "all_scientific_checks_pass": all_checks,
    }
    deterioration = {
        "mean_equal_source_delta_below_negative_boundary": primary_delta
        < gates["large_deterioration_delta_strictly_less_than"],
        "mean_major_recall_does_not_improve_by_0p05": major_delta < 0.05,
        "mean_destroyed_recall_does_not_improve_by_0p05": destroyed_delta < 0.05,
        "mean_dangerous_false_negatives_do_not_decrease": dangerous["delta"] >= 0.0,
        "loses_at_least_two_of_three_paired_seeds": losses >= gates["wins_required"],
        "all_scientific_checks_pass": all_checks,
    }
    decision = (
        "NEEDS FULL DATA — STRONG IMPROVEMENT ELIGIBLE FOR FIVE-SEED CONFIRMATION"
        if all(strong.values())
        else "NEEDS FULL DATA — LARGE DETERIORATION"
        if all(deterioration.values())
        else "NEEDS FULL DATA — INCONCLUSIVE"
    )
    report = {
        "status": "PASS",
        "candidate_id": CANDIDATE_ID,
        "control": "Y8-UAV-R160",
        "seeds": list(ALL_PAIRED_SEEDS),
        "three_seed_screen_complete": True,
        "total_scientific_epochs": 90,
        "checkpoint_threshold_pairs_evaluated": 1710,
        "all_scientific_checks_pass": all_checks,
        "mean_candidate_minus_control": {
            "classification": classification,
            "class_metrics": class_metrics,
            "dangerous_false_negative_count": dangerous,
            "source_macro_f1": source_metrics,
            "segmentation": segmentation,
        },
        "paired_seed_results": paired,
        "paired_seed_wins": wins,
        "paired_seed_losses": losses,
        "paired_seed_ties": 3 - wins - losses,
        "mean_nonnegative_source_count": nonnegative_sources,
        "registered_strong_boundary": gates["strong_improvement_delta_strictly_greater_than"],
        "strong_improvement_checks": strong,
        "large_deterioration_checks": deterioration,
        "scientific_decision": decision,
        "keep_allowed": False,
        "five_seed_confirmation_completed": False,
        "seeds_59_and_71_authorized": False,
        "other_candidate_authorized": False,
        "repeat_authorized": False,
        "claim_boundary": candidate["interpretation_boundary"],
        "final_event": copy.deepcopy(candidate["final_event"]),
        "next_gate": "MIGUEL_REVIEWS_ROT3_THREE_SEED_SCREEN_BEFORE_ANY_FIVE_SEED_CONFIRMATION_OR_OTHER_CANDIDATE",
    }
    path = ROOT / f"reports/yolov8_uav/{CANDIDATE_ID}/three_seed_comparison.json"
    if write_report:
        write_json(path, report)
        report["report"] = path.relative_to(ROOT).as_posix()
        report["report_sha256"] = sha256_file(path)
    return report


def complete_seed(candidate_path: Path, candidate: dict[str, Any], seed: int, result: dict[str, Any]) -> None:
    record = candidate["seeds"][str(seed)]
    record["authorization_consumed"] = True
    record["completed"] = True
    candidate["completed_scientific_seeds"] = sorted(set(candidate["completed_scientific_seeds"] + [seed]))
    candidate[f"seed_{seed}_result"] = result
    if seed == 29:
        candidate["seeds"]["43"]["blocked_until_prior_seed_pass"] = False
        candidate["status"] = "SCIENTIFIC_SEED29_COMPLETE_SEED43_AUTHORIZED_NOT_STARTED"
    else:
        candidate["status"] = "THREE_SCIENTIFIC_SEEDS_COMPLETE_WAITING_MIGUEL_REVIEW"
        candidate["scientific_decision"] = result["three_seed_comparison"]["scientific_decision"]
    write_json(candidate_path, candidate)
    update_state(candidate_path, candidate, seed, consumed=True, completed=True, result=result)


def recovered_seed43_result(candidate: dict[str, Any], *, write_report: bool) -> dict[str, Any]:
    """Finish only the aggregation/state step for an already completed seed 43."""
    _, report_root, _ = seed_paths(candidate, 43)
    summary_path = report_root / "summary.json"
    comparison_path = report_root / "comparison_to_r160_seed43.json"
    summary = read_json(summary_path)
    comparison = read_json(comparison_path)
    aggregate = aggregate_three_seeds(candidate, write_report=write_report)
    return {
        "status": "PASS",
        "candidate_id": CANDIDATE_ID,
        "seed": 43,
        "scientific_epochs_completed": summary["training"]["epochs"],
        "epoch_checkpoints": summary["training"]["epoch_checkpoint_count"],
        "checkpoint_threshold_pairs_evaluated": 570,
        "decision": aggregate["scientific_decision"],
        "keep_allowed": False,
        "selected_epoch": comparison["selected_checkpoint"]["epoch"],
        "selected_confidence_threshold": comparison["selected_checkpoint"]["confidence_threshold"],
        "equal_source_macro_f1": comparison["equal_source_macro_f1"]["candidate"],
        "equal_source_macro_f1_delta": comparison["equal_source_macro_f1"]["delta"],
        "major_recall": comparison["major_recall"]["candidate"],
        "destroyed_recall": comparison["destroyed_recall"]["candidate"],
        "dangerous_false_negative_count": comparison["dangerous_false_negative_count"]["candidate"],
        "all_scientific_checks_pass": all(summary["checks"].values()),
        "authorization_consumed": True,
        "repeat_authorized": False,
        "other_candidate_authorized": False,
        "laura_references": 0,
        "laura_source_reads": 0,
        "summary_report": summary_path.relative_to(ROOT).as_posix(),
        "summary_report_sha256": sha256_file(summary_path),
        "comparison_report": comparison_path.relative_to(ROOT).as_posix(),
        "comparison_report_sha256": sha256_file(comparison_path),
        "claim_boundary": candidate["interpretation_boundary"],
        "postprocessing_recovery": {
            "status": "RECOVERED_FROM_AGGREGATION_KEYERROR",
            "original_error": "KeyError: 'delta'",
            "training_rerun": False,
            "model_loaded": False,
            "epochs_started_during_recovery": 0,
            "existing_seed43_epochs_reused": 30,
            "existing_seed43_checkpoints_reused": 30,
            "existing_seed43_checkpoint_threshold_pairs_reused": 570,
        },
        "three_seed_comparison": aggregate,
        "next_gate": "MIGUEL_REVIEWS_ROT3_THREE_SEED_SCREEN_BEFORE_ANY_FIVE_SEED_CONFIRMATION_OR_OTHER_CANDIDATE",
    }


def recover_seed43_postprocessing(candidate_path: Path, candidate: dict[str, Any]) -> dict[str, Any]:
    result = recovered_seed43_result(candidate, write_report=True)
    candidate["seed_43_postprocessing_recovery"] = copy.deepcopy(
        result["postprocessing_recovery"]
    )
    complete_seed(candidate_path, candidate, 43, result)
    return result


def mark_failed(candidate_path: Path, error: Exception, seed: int) -> None:
    candidate = read_json(candidate_path)
    record = candidate["seeds"][str(seed)]
    if record.get("authorization_consumed") is not True or record.get("completed") is True:
        return
    failure = {
        "status": "FAILED_AUTHORIZATION_CONSUMED",
        "candidate_id": CANDIDATE_ID,
        "seed": seed,
        "error_type": type(error).__name__,
        "error_message": str(error),
        "rerun_authorized": False,
        "next_gate": "RETURN_FAILURE_TO_MIGUEL_DO_NOT_RERUN",
    }
    write_json(project_path(record["failure_report"]), failure)
    candidate["status"] = f"SCIENTIFIC_SEED{seed}_ATTEMPT_FAILED_AUTHORIZATION_CONSUMED"
    candidate[f"seed_{seed}_failure"] = failure
    write_json(candidate_path, candidate)
    update_state(candidate_path, candidate, seed, consumed=True, completed=False, result=failure, failed=True)


def run_seed(candidate_path: Path, candidate: dict[str, Any], seed: int) -> dict[str, Any]:
    validated = validate_only(candidate, seed)
    runtime = validated["runtime"]
    run = validated["run_config"]
    rows = validated["rows"]
    input_audit = validated["input_audit"]
    environment = validated["environment"]
    output_root, report_root, _ = seed_paths(candidate, seed)
    output_root.mkdir(parents=True, exist_ok=False)
    write_json(output_root / "authorization_snapshot.json", candidate["authorization"])
    write_json(output_root / "input_audit.json", input_audit)
    write_json(output_root / "resolved_scientific_config.json", run)
    write_json(output_root / "environment.json", environment)
    consume_authorization(candidate_path, candidate, seed)
    training = yolo_baseline.run_training(run, output_root, input_audit)
    require(training["model_metrics_extracted"] is True, "Scientific metrics remained locked")
    require(training["epochs_completed"] == EPOCHS, "Scientific training did not complete 30 epochs")
    require(training["epoch_checkpoint_count"] == EPOCHS, "Scientific training lacks 30 checkpoints")
    require(training["registered_augmentation_profile"] == runtime["profile"], "Completed ROT3 profile changed")
    summary = yolo_baseline.run_evaluation(run, output_root, rows, input_audit, training)
    require(summary["status"] == "COMPLETE", "Scientific evaluation did not complete")
    require(all(summary["checks"].values()), "A scientific evaluation check failed")
    candidate_summary = summary_for_comparison(summary, yolo_baseline.sanitized_summary)
    comparison = compare_to_r160(runtime, CANDIDATE_ID, candidate_summary)
    comparison.update(
        {
            "seed": seed,
            "profile": copy.deepcopy(runtime["profile"]),
            "frozen_split_decision": runtime["dataset"]["split_decision"],
            "other_seed_authorized": False,
            "repeat_authorized": False,
            "other_candidate_authorized": False,
            "final_event": copy.deepcopy(candidate["final_event"]),
            "next_gate": (
                "RUN_ROT3_SEED43_AFTER_CONFIRMING_SEED29_HANDOFF_PASS"
                if seed == 29
                else "MIGUEL_REVIEWS_ROT3_THREE_SEED_SCREEN_BEFORE_ANY_FIVE_SEED_CONFIRMATION_OR_OTHER_CANDIDATE"
            ),
        }
    )
    comparison_name = f"comparison_to_r160_seed{seed}.json"
    write_json(output_root / comparison_name, comparison)
    write_json(report_root / comparison_name, comparison)
    result = {
        "status": "PASS",
        "candidate_id": CANDIDATE_ID,
        "seed": seed,
        "scientific_epochs_completed": training["epochs_completed"],
        "epoch_checkpoints": training["epoch_checkpoint_count"],
        "checkpoint_threshold_pairs_evaluated": 570,
        "decision": comparison["scientific_decision"],
        "keep_allowed": False,
        "selected_epoch": comparison["selected_checkpoint"]["epoch"],
        "selected_confidence_threshold": comparison["selected_checkpoint"]["confidence_threshold"],
        "equal_source_macro_f1": comparison["equal_source_macro_f1"]["candidate"],
        "equal_source_macro_f1_delta": comparison["equal_source_macro_f1"]["delta"],
        "major_recall": comparison["major_recall"]["candidate"],
        "destroyed_recall": comparison["destroyed_recall"]["candidate"],
        "dangerous_false_negative_count": comparison["dangerous_false_negative_count"]["candidate"],
        "all_scientific_checks_pass": True,
        "authorization_consumed": True,
        "repeat_authorized": False,
        "other_candidate_authorized": False,
        "laura_references": 0,
        "laura_source_reads": 0,
        "summary_report": (report_root / "summary.json").relative_to(ROOT).as_posix(),
        "summary_report_sha256": sha256_file(report_root / "summary.json"),
        "comparison_report": (report_root / comparison_name).relative_to(ROOT).as_posix(),
        "comparison_report_sha256": sha256_file(report_root / comparison_name),
        "claim_boundary": candidate["interpretation_boundary"],
        "next_gate": comparison["next_gate"],
    }
    if seed == 43:
        result["three_seed_comparison"] = aggregate_three_seeds(candidate)
        result["decision"] = result["three_seed_comparison"]["scientific_decision"]
    complete_seed(candidate_path, candidate, seed, result)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--seed", type=int, required=True, choices=AUTHORIZED_SEEDS)
    parser.add_argument(
        "--stage",
        choices=("validate", "all", "recover-validate", "recover"),
        default="validate",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    candidate_path = args.config.resolve()
    if args.stage in ("recover-validate", "recover"):
        require(args.seed == 43, "Postprocessing recovery is restricted to seed 43")
        candidate = load_seed43_postprocessing_recovery(candidate_path)
        if args.stage == "recover-validate":
            result = recovered_seed43_result(candidate, write_report=False)
            preflight = {
                "status": "PASS",
                "candidate_id": CANDIDATE_ID,
                "seed": 43,
                "recovery_scope": "AGGREGATION_AND_STATE_ONLY",
                "existing_scientific_epochs_verified": result["scientific_epochs_completed"],
                "existing_epoch_checkpoints_verified": result["epoch_checkpoints"],
                "existing_checkpoint_threshold_pairs_verified": result[
                    "checkpoint_threshold_pairs_evaluated"
                ],
                "all_scientific_checks_pass": result["all_scientific_checks_pass"],
                "training_rerun": False,
                "model_loaded": False,
                "epochs_started": 0,
                "laura_references": 0,
                "laura_source_reads": 0,
                "computed_three_seed_decision": result["decision"],
                "keep_allowed": False,
                "next_gate": "RUN_ONCE_WITH_STAGE_RECOVER_NO_TRAINING",
            }
            logger.info("ADVISOR_ROT3_SEED43_POSTPROCESSING_RECOVERY_PREFLIGHT_BEGIN")
            logger.info(json.dumps(preflight, indent=2, sort_keys=True))
            logger.info("ADVISOR_ROT3_SEED43_POSTPROCESSING_RECOVERY_PREFLIGHT_END")
            return
        result = recover_seed43_postprocessing(candidate_path, candidate)
        logger.info("ADVISOR_ROT3_SEED43_POSTPROCESSING_RECOVERY_HANDOFF_BEGIN")
        logger.info(json.dumps(result, indent=2, sort_keys=True))
        logger.info("ADVISOR_ROT3_SEED43_POSTPROCESSING_RECOVERY_HANDOFF_END")
        return
    candidate = load_candidate(candidate_path, args.seed)
    if args.stage == "validate":
        validated = validate_only(candidate, args.seed)
        result = {
            "status": "PASS",
            "candidate_id": CANDIDATE_ID,
            "seed_authorized": args.seed,
            "scientific_epochs_authorized": EPOCHS,
            "samples": validated["input_audit"]["total"],
            "train": validated["input_audit"]["counts"]["TRAIN"],
            "validation": validated["input_audit"]["counts"]["VALIDATION"],
            "input_size": 160,
            "batch": 16,
            "device": "cpu",
            "epochs_started": 0,
            "model_loaded": False,
            "repeat_authorized": False,
            "other_candidate_authorized": False,
            "laura_references": 0,
            "laura_source_reads": 0,
            "next_gate": f"RUN_EXACTLY_ONCE_ROT3_SEED_{args.seed}_WITH_STAGE_ALL",
        }
        logger.info("ADVISOR_ROT3_LATER_SEED_PREFLIGHT_BEGIN")
        logger.info(json.dumps(result, indent=2, sort_keys=True))
        logger.info("ADVISOR_ROT3_LATER_SEED_PREFLIGHT_END")
        return
    try:
        result = run_seed(candidate_path, candidate, args.seed)
    except Exception as exc:
        mark_failed(candidate_path, exc, args.seed)
        raise
    logger.info("ADVISOR_ROT3_LATER_SEED_SCIENTIFIC_HANDOFF_BEGIN")
    logger.info(json.dumps(result, indent=2, sort_keys=True))
    logger.info("ADVISOR_ROT3_LATER_SEED_SCIENTIFIC_HANDOFF_END")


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
        logger.error("ADVISOR_ROT3_LATER_SEED_SCIENTIFIC_FAILURE_HANDOFF_BEGIN")
        logger.error(json.dumps(failure, indent=2, sort_keys=True))
        logger.error("ADVISOR_ROT3_LATER_SEED_SCIENTIFIC_FAILURE_HANDOFF_END")
        raise
