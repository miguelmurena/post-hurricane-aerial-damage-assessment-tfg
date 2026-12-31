#!/usr/bin/env python3
"""Run and aggregate the paired M10-R160 scientific seeds 17, 29 and 43."""

from __future__ import annotations

import argparse
import copy
import json
import statistics
from pathlib import Path
from typing import Any, Mapping, Sequence

from uavdamage._logging import get_logger
from uavdamage._paths import ROOT
from uavdamage.experiments.yolo.phase11 import audit_yolov8_uav_phase11_p06_combo_m10_r160 as audit
from uavdamage.experiments.yolo import run_yolov8_uav_phase9_baseline as yolo_baseline

logger = get_logger(__name__)

shared = yolo_baseline  # Historical module alias.


DEFAULT_CONFIG = ROOT / "configs/yolov8_uav_phase11_p06_combo_m10_r160.json"
CANDIDATE_ID = "Y8-UAV-COMBO-M10-R160"
SEEDS = (17, 29, 43)
TIMING_REPORT = ROOT / "reports/yolov8_uav/Y8-UAV-COMBO-M10-R160/timing_epoch.json"
REPORT_ROOT = ROOT / "reports/yolov8_uav/Y8-UAV-COMBO-M10-R160"
BOUNDARY = 0.01942753750200593
MAX_RECALL_DROP = 0.05
EXPERIMENT_IDS = {
    "baseline": "Y8-UAV-B00",
    "margin_10": "Y8-UAV-M10",
    "resolution_160": "Y8-UAV-R160",
    "combo": CANDIDATE_ID,
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def summary_path(experiment: str, seed: int) -> Path:
    experiment_id = EXPERIMENT_IDS[experiment]
    if experiment == "combo":
        return REPORT_ROOT / f"seed{seed}" / "summary.json"
    if seed == 17:
        return ROOT / "reports/yolov8_uav" / experiment_id / "summary.json"
    return ROOT / "reports/yolov8_uav" / experiment_id / f"seed{seed}" / "summary.json"


def load_summary(experiment: str, seed: int) -> dict[str, Any]:
    path = summary_path(experiment, seed)
    require(path.is_file(), f"Missing completed summary: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    require(payload.get("status") == "COMPLETE", f"Summary is not complete: {path}")
    return payload


def load_candidate(path: Path, stage: str) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    require(config["candidate_id"] == CANDIDATE_ID, "Runner is restricted to M10-R160")
    require(config["control"] == "Y8-UAV-R160", "Control changed")
    require(config["protocol_id"] == "Y8-UAV-PROTOCOL-v1", "Protocol changed")
    require(config["dataset"]["materialized"] is True, "Dataset not materialized")
    require(tuple(config["scientific_seeds"]) == SEEDS, "Authorized seeds changed")
    require(config["decision_rule"]["keep_allowed"] is False, "KEEP is not allowed here")
    if stage == "approve":
        require(config["timing_epoch_completed"] is True, "Timing epoch has not completed")
    else:
        require(
            config["scientific_training_authorized"] is True,
            "Run the approve stage after a passing timing epoch",
        )
    return config


def approve_time(config_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    require(TIMING_REPORT.is_file(), "Timing report is missing")
    timing = json.loads(TIMING_REPORT.read_text(encoding="utf-8"))
    require(timing["status"] == "PASS", "Timing did not pass")
    projected = float(timing["projected_30_epoch_minutes"])
    require(
        projected <= float(config["cost"]["hard_stop_above_minutes"]),
        f"Projected {projected:.2f} minutes per run exceeds the 240-minute hard stop",
    )
    config["scientific_training_authorized"] = True
    config["status"] = "SCIENTIFIC_TRAINING_AUTHORIZED_NOT_STARTED"
    config["cost"]["approved_projection_minutes_per_run"] = projected
    config["cost"]["approved_by"] = "Miguel"
    config["cost"]["approval_basis"] = "pre-authorized conditional gate; measured seed-17 timing on the Apple M2"
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return {
        "status": "PASS",
        "candidate_id": CANDIDATE_ID,
        "approved_projection_minutes_per_run": projected,
        "approved_total_minutes_three_seeds": projected * 3.0,
        "seeds_authorized": list(SEEDS),
        "epochs_started": 0,
        "next_gate": "RUN_SEED_17_THEN_29_THEN_43",
    }


def build_run_config(config: dict[str, Any], seed: int) -> dict[str, Any]:
    run = audit.build_training_config(config, seed=seed, epochs=30)
    audit.validate_training_config(config, run, seed=seed, epochs=30)
    run_id = f"{CANDIDATE_ID}__margin_10_resolution_160__seed{seed}"
    run.update(
        {
            "run_id": run_id,
            "status": "IN_PROGRESS",
            "output_root": f"outputs/yolov8_uav/{CANDIDATE_ID}/{run_id}",
            "sanitized_report_root": f"reports/yolov8_uav/{CANDIDATE_ID}/seed{seed}",
            "phase11_candidate": {
                "candidate_id": CANDIDATE_ID,
                "control": "Y8-UAV-R160",
                "candidate_type": "DATASET_LEVEL_MARGIN_BY_RESOLUTION_INTERACTION",
                "context_margin_fraction": 0.1,
                "input_size": 160,
                "seed": seed,
                "seeds_authorized": list(SEEDS),
                "keep_allowed": False,
                "interaction_estimand": config["decision_rule"]["interaction_estimand"],
            },
        }
    )
    run["training"]["run_name"] = run_id
    target = run["evaluation"]["target_rasterization"]
    target["reference_root"] = config["dataset"]["evaluation_target_root"]
    target["required_combined_mask_sha256"] = config["dataset"][
        "expected_evaluation_target_sha256"
    ]
    return run


def validate_run(config: dict[str, Any], seed: int):
    run = build_run_config(config, seed)
    rows, input_audit = yolo_baseline.validate_inputs(run)
    environment = yolo_baseline.environment_record(run)
    yolo_baseline.validate_environment(run, environment)
    require(input_audit["total"] == 3242, "Full population not used")
    require(input_audit["counts"] == {"TRAIN": 2270, "VALIDATION": 972}, "Split changed")
    require(input_audit["zero_augmentation"], "Augmentation entered the run")
    require(input_audit["final_event_audit"]["sealed_references"] == 0, "Final event entered")
    require(input_audit["source_data_reads_from_final_event"] == 0, "Final event was read")
    return run, rows, input_audit, environment


def scientific_checks(summary: Mapping[str, Any]) -> dict[str, bool]:
    checks = summary["checks"]
    required = (
        "all_30_epoch_checkpoints_present",
        "all_30_epochs_completed",
        "all_30_epochs_evaluated",
        "all_570_epoch_threshold_pairs_evaluated",
        "all_evaluation_targets_match_phase7_exactly",
        "alpha_validity_adapter_used",
        "automatic_mixed_precision_disabled",
        "full_frozen_manifest_used",
        "zero_augmentation",
        "zero_final_event_references",
        "zero_final_event_source_reads",
    )
    return {name: bool(checks.get(name, False)) for name in required}


def equal_source_macro_f1(summary: Mapping[str, Any]) -> float:
    sources = summary["metrics_by_source"]
    require(len(sources) == 5, "Expected five source metrics")
    return statistics.fmean(float(row["macro_f1"]) for row in sources.values())


def run_row(experiment: str, seed: int, summary: Mapping[str, Any]) -> dict[str, Any]:
    pooled = summary["pooled_metrics"]
    classes = pooled["class_metrics"]
    checks = scientific_checks(summary)
    return {
        "experiment": experiment,
        "experiment_id": EXPERIMENT_IDS[experiment],
        "seed": seed,
        "equal_source_macro_f1": equal_source_macro_f1(summary),
        "pooled_macro_f1": float(pooled["macro_f1"]),
        "pooled_weighted_f1": float(pooled["weighted_f1"]),
        "balanced_accuracy": float(pooled["balanced_accuracy"]),
        "minor_f1": float(classes["minor damage"]["f1"]),
        "minor_recall": float(classes["minor damage"]["recall"]),
        "major_recall": float(classes["major damage"]["recall"]),
        "destroyed_recall": float(classes["destroyed"]["recall"]),
        "combined_major_destroyed_recall": float(pooled["combined_major_destroyed_recall"]),
        "dangerous_false_negative_count": int(pooled["dangerous_false_negative_count"]),
        "building_coverage": float(pooled["building_coverage"]),
        "missed_building_rate": float(pooled["missed_building_rate"]),
        "ignore_aware_mask_map50_95": float(pooled["ignore_aware_mask_map50_95"]),
        "ignore_aware_foreground_mean_iou": float(pooled["ignore_aware_foreground_mean_iou"]),
        "ignore_aware_dice": float(pooled["ignore_aware_dice"]),
        "source_macro_f1": {
            source: float(values["macro_f1"])
            for source, values in sorted(summary["metrics_by_source"].items())
        },
        "scientific_checks": checks,
        "all_scientific_checks_pass": all(checks.values()),
    }


METRICS = (
    "equal_source_macro_f1",
    "pooled_macro_f1",
    "pooled_weighted_f1",
    "balanced_accuracy",
    "minor_f1",
    "minor_recall",
    "major_recall",
    "destroyed_recall",
    "combined_major_destroyed_recall",
    "dangerous_false_negative_count",
    "building_coverage",
    "missed_building_rate",
    "ignore_aware_mask_map50_95",
    "ignore_aware_foreground_mean_iou",
    "ignore_aware_dice",
)


def seed_comparison(seed: int, candidate_summary: Mapping[str, Any]) -> dict[str, Any]:
    candidate = run_row("combo", seed, candidate_summary)
    control = run_row("resolution_160", seed, load_summary("resolution_160", seed))
    return {
        "status": "PASS",
        "candidate_id": CANDIDATE_ID,
        "control": "Y8-UAV-R160",
        "seed": seed,
        "single_variable_comparison": "10 percent context margin versus 0 percent at 160px",
        "candidate_metrics": candidate,
        "control_metrics": control,
        "candidate_minus_r160": {
            metric: float(candidate[metric]) - float(control[metric]) for metric in METRICS
        },
        "source_macro_f1_deltas": {
            source: candidate["source_macro_f1"][source] - control["source_macro_f1"][source]
            for source in sorted(control["source_macro_f1"])
        },
        "keep_allowed": False,
        "final_event": {"name": "Hurricane Laura", "status": "SEALED", "references": 0, "source_reads": 0},
    }


def mean(rows: Sequence[Mapping[str, Any]], key: str) -> float:
    return statistics.fmean(float(row[key]) for row in rows)


def aggregate_three_seeds() -> dict[str, Any]:
    rows = {
        experiment: [run_row(experiment, seed, load_summary(experiment, seed)) for seed in SEEDS]
        for experiment in ("baseline", "margin_10", "resolution_160", "combo")
    }
    by_seed = {
        experiment: {int(row["seed"]): row for row in experiment_rows}
        for experiment, experiment_rows in rows.items()
    }
    paired = []
    for seed in SEEDS:
        combo = by_seed["combo"][seed]
        r160 = by_seed["resolution_160"][seed]
        m10 = by_seed["margin_10"][seed]
        b00 = by_seed["baseline"][seed]
        direct = {metric: float(combo[metric]) - float(r160[metric]) for metric in METRICS}
        interaction = {
            metric: direct[metric] - (float(m10[metric]) - float(b00[metric]))
            for metric in METRICS
        }
        paired.append(
            {
                "seed": seed,
                "m10_r160_minus_r160": direct,
                "m10_96_minus_b00_96": {
                    metric: float(m10[metric]) - float(b00[metric]) for metric in METRICS
                },
                "difference_of_differences_interaction": interaction,
            }
        )

    mean_direct = {
        metric: statistics.fmean(row["m10_r160_minus_r160"][metric] for row in paired)
        for metric in METRICS
    }
    mean_interaction = {
        metric: statistics.fmean(row["difference_of_differences_interaction"][metric] for row in paired)
        for metric in METRICS
    }
    source_deltas = {
        source: statistics.fmean(
            by_seed["combo"][seed]["source_macro_f1"][source]
            - by_seed["resolution_160"][seed]["source_macro_f1"][source]
            for seed in SEEDS
        )
        for source in sorted(by_seed["combo"][17]["source_macro_f1"])
    }
    all_checks = all(row["all_scientific_checks_pass"] for experiment in rows.values() for row in experiment)
    strong_checks = {
        "mean_equal_source_delta_strictly_above_boundary": mean_direct["equal_source_macro_f1"] > BOUNDARY,
        "at_least_three_nonnegative_source_deltas": sum(value >= 0.0 for value in source_deltas.values()) >= 3,
        "mean_major_recall_drop_within_0p05": mean_direct["major_recall"] >= -MAX_RECALL_DROP,
        "mean_destroyed_recall_drop_within_0p05": mean_direct["destroyed_recall"] >= -MAX_RECALL_DROP,
        "all_scientific_checks_pass": all_checks,
    }
    reject_checks = {
        "mean_equal_source_delta_strictly_below_negative_boundary": mean_direct["equal_source_macro_f1"] < -BOUNDARY,
        "mean_major_recall_does_not_improve_by_0p05": mean_direct["major_recall"] < 0.05,
        "mean_destroyed_recall_does_not_improve_by_0p05": mean_direct["destroyed_recall"] < 0.05,
        "mean_dangerous_false_negatives_do_not_decrease": mean_direct["dangerous_false_negative_count"] >= 0,
        "all_scientific_checks_pass": all_checks,
    }
    if all(strong_checks.values()):
        decision = "NEEDS FULL DATA — STRONG IMPROVEMENT"
    elif all(reject_checks.values()):
        decision = "REJECT"
    else:
        decision = "NEEDS FULL DATA — INCONCLUSIVE"

    result = {
        "status": "COMPLETE",
        "candidate_id": CANDIDATE_ID,
        "control": "Y8-UAV-R160",
        "paired_seeds": list(SEEDS),
        "decision": decision,
        "keep_allowed": False,
        "primary_metric": "equal_source_macro_f1",
        "decision_boundary": BOUNDARY,
        "mean_candidate_metrics": {metric: mean(rows["combo"], metric) for metric in METRICS},
        "mean_control_metrics": {metric: mean(rows["resolution_160"], metric) for metric in METRICS},
        "mean_candidate_minus_r160": mean_direct,
        "mean_source_macro_f1_deltas": source_deltas,
        "strong_improvement_checks": strong_checks,
        "large_deterioration_reject_checks": reject_checks,
        "paired_seed_results": paired,
        "interaction": {
            "estimand": "(M10-R160 minus R160) minus (M10-96 minus B00-96)",
            "mean_difference_of_differences": mean_interaction,
            "interpretation": "diagnostic only; no post-hoc acceptance threshold",
        },
        "minority_class_focus": {
            "mean_minor_f1_delta_vs_r160": mean_direct["minor_f1"],
            "mean_minor_recall_delta_vs_r160": mean_direct["minor_recall"],
            "mean_major_recall_delta_vs_r160": mean_direct["major_recall"],
            "mean_destroyed_recall_delta_vs_r160": mean_direct["destroyed_recall"],
            "mean_building_coverage_delta_vs_r160": mean_direct["building_coverage"],
        },
        "claim_boundary": "Within-source development validation on five known UAV sources only",
        "final_event": {"name": "Hurricane Laura", "status": "SEALED", "references": 0, "source_reads": 0},
        "next_gate": "RETURN_THE_RESULTS_PACKAGE_TO_MIGUEL_FOR_REVIEW",
    }
    yolo_baseline.write_json(REPORT_ROOT / "three_seed_comparison_and_interaction.json", result)
    return result


def completed_training(output_root: Path) -> dict[str, Any] | None:
    path = output_root / "training_complete.json"
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    require(payload.get("status") == "PASS", "Existing training record is not PASS")
    require(payload.get("epochs_completed") == 30, "Existing training has wrong epoch count")
    require(payload.get("epoch_checkpoint_count") == 30, "Existing training is missing checkpoints")
    return payload


def record_completed_seed(config_path: Path, config: dict[str, Any], seed: int) -> None:
    completed = sorted(set(config.get("completed_scientific_seeds", [])) | {seed})
    config["completed_scientific_seeds"] = completed
    config["status"] = (
        "THREE_AUTHORIZED_SEEDS_COMPLETE_RESULTS_READY_FOR_RETURN"
        if tuple(completed) == SEEDS
        else "SCIENTIFIC_TRAINING_IN_PROGRESS"
    )
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def run_seed(config_path: Path, config: dict[str, Any], seed: int, stage: str) -> dict[str, Any]:
    require(seed in SEEDS, f"Unauthorized seed: {seed}")
    completed = set(config.get("completed_scientific_seeds", []))
    required_previous = set(SEEDS[: SEEDS.index(seed)])
    require(required_previous <= completed, f"Run earlier seeds first: {sorted(required_previous - completed)}")
    run, rows, input_audit, environment = validate_run(config, seed)
    if stage == "validate":
        return {"status": "PASS", "candidate_id": CANDIDATE_ID, "seed": seed, "epochs_started": 0, "samples": 3242}

    output_root = project_path(run["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    yolo_baseline.write_json(output_root / "resolved_combo_config.json", run)
    yolo_baseline.write_json(output_root / "input_audit.json", input_audit)
    yolo_baseline.write_json(output_root / "environment.json", environment)
    yolo_baseline.write_json(output_root / "authorization_snapshot.json", config["authorization"])
    existing_summary = output_root / "summary.json"
    if existing_summary.is_file():
        summary = json.loads(existing_summary.read_text(encoding="utf-8"))
        require(summary.get("status") == "COMPLETE", "Existing summary is incomplete")
    else:
        training = completed_training(output_root)
        if training is None:
            training = yolo_baseline.run_training(run, output_root, input_audit)
        if stage == "train":
            return training
        summary = yolo_baseline.run_evaluation(run, output_root, rows, input_audit, training)
        summary["phase11_candidate"] = copy.deepcopy(run["phase11_candidate"])
        yolo_baseline.write_json(output_root / "summary.json", summary)

    if stage == "train":
        return completed_training(output_root) or {"status": "PASS"}
    report_root = project_path(run["sanitized_report_root"])
    sanitized = yolo_baseline.sanitized_summary(summary)
    yolo_baseline.write_json(report_root / "summary.json", sanitized)
    comparison = seed_comparison(seed, sanitized)
    yolo_baseline.write_json(report_root / f"comparison_to_r160_seed{seed}.json", comparison)
    record_completed_seed(config_path, config, seed)
    if seed == 43:
        return aggregate_three_seeds()
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--stage", choices=("approve", "validate", "train", "all"), default="validate")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_candidate(args.config, args.stage)
    if args.stage == "approve":
        result = approve_time(args.config, config)
    else:
        require(args.seed is not None, "A seed is required: --seed 17, 29 or 43")
        result = run_seed(args.config, config, args.seed, args.stage)
    logger.info("M10_R160_SCIENTIFIC_HANDOFF_BEGIN")
    logger.info(
        json.dumps(
            {
                "status": result.get("status", "PASS"),
                "candidate_id": CANDIDATE_ID,
                "stage": args.stage,
                "seed": args.seed,
                "keep_allowed": False,
                "next_gate": result.get("next_gate", "CONTINUE_AUTHORIZED_SEQUENCE"),
            },
            indent=2,
            sort_keys=True,
        )
    )
    logger.info("M10_R160_SCIENTIFIC_HANDOFF_END")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        logger.error("M10_R160_SCIENTIFIC_FAILURE_HANDOFF_BEGIN")
        logger.error(
            json.dumps(
                {
                    "status": "FAIL",
                    "candidate_id": CANDIDATE_ID,
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                    "rerun_authorized": False,
                    "instruction": "DO_NOT_RERUN_RETURN_THIS_BLOCK",
                },
                indent=2,
            )
        )
        logger.error("M10_R160_SCIENTIFIC_FAILURE_HANDOFF_END")
        raise
