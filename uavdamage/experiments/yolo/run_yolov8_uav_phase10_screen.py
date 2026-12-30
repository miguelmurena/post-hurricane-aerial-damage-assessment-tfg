#!/usr/bin/env python3
"""Run the approved seed-17 phase-10 YOLOv8 UAV resource screen."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

from uavdamage._logging import get_logger
from uavdamage._paths import ROOT
from uavdamage.experiments.yolo import run_yolov8_uav_phase9_baseline as yolo_baseline

logger = get_logger(__name__)

shared = yolo_baseline  # Historical module alias.


DEFAULT_CONFIG = ROOT / "configs/yolov8_uav_phase10.json"
APPROVED_VARIANTS = ("resolution_160", "margin_10")


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def load_screen_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    require(config["phase"] == 10, "Unexpected phase")
    require(
        config["status"] in {"APPROVED_INITIAL_SCREEN", "COMPLETE"},
        "The phase-10 screen is neither approved nor complete",
    )
    approved = config["approved_screen"]
    require(approved["design"] == "staged", "Unexpected screen design")
    require(approved["initial_seed"] == 17, "Initial screen seed changed")
    require(
        approved["initial_run_order"] == list(APPROVED_VARIANTS),
        "Approved phase-10 run order changed",
    )
    require(
        approved["initial_result_label"] == "NEEDS FULL DATA",
        "A single seed cannot produce a final candidate decision",
    )
    require(
        set(config["full_screen_runs"]) == set(APPROVED_VARIANTS),
        "Unexpected full-screen variant set",
    )
    return config


def build_run_config(
    screen: dict[str, Any], variant_name: str
) -> dict[str, Any]:
    require(variant_name in APPROVED_VARIANTS, f"Unapproved variant: {variant_name}")
    variant = screen["full_screen_runs"][variant_name]
    require(
        variant["status"] in {"APPROVED", "COMPLETE"},
        f"Variant is neither approved nor complete: {variant_name}",
    )
    run_id = variant.get("run_id") or variant["run_id_pattern"].format(seed=17)
    baseline = yolo_baseline.load_config(project_path(screen["baseline_config"]))
    run_config = copy.deepcopy(baseline)
    run_config.update(
        {
            "experiment_id": variant["experiment_id"],
            "run_id": run_id,
            "phase": 10,
            "status": "IN_PROGRESS",
            "dataset_id": variant["dataset_id"],
            "dataset_summary": variant["dataset_summary"],
            "materialized_manifest": variant["materialized_manifest"],
            "dataset_yaml": variant["dataset_yaml"],
            "expected_dataset_sha256": variant["expected_dataset_sha256"],
            "expected_effective_assignment_sha256": screen[
                "expected_effective_assignment_sha256"
            ],
            "expected_materialized_manifest_sha256": variant[
                "expected_materialized_manifest_sha256"
            ],
            "expected_counts": copy.deepcopy(screen["expected_counts"]),
            "output_root": variant["output_root"],
            "sanitized_report_root": variant["sanitized_report_root"],
            "phase10_screen": {
                "variant_name": variant_name,
                "changed_variable": variant["changed_variable"],
                "baseline_experiment_id": screen["baseline_experiment_id"],
                "screen_design": "staged",
                "seed": 17,
                "decision_label": "NEEDS FULL DATA",
                "keep_or_definitive_reject_allowed": False,
            },
        }
    )
    run_config["training"]["imgsz"] = int(variant["input_size"])
    run_config["training"]["run_name"] = run_id
    validate_controlled_run_config(screen, baseline, run_config, variant_name)
    return run_config


def validate_controlled_run_config(
    screen: dict[str, Any],
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    variant_name: str,
) -> None:
    require(candidate["phase"] == 10, "Candidate phase changed")
    require(candidate["protocol_id"] == baseline["protocol_id"], "Protocol changed")
    require(candidate["weights"] == baseline["weights"], "Initial weights changed")
    require(candidate["environment"] == baseline["environment"], "Environment changed")
    require(candidate["evaluation"] == baseline["evaluation"], "Evaluation rule changed")
    require(candidate["expected_counts"] == baseline["expected_counts"], "Population changed")
    require(candidate["final_event_seal"] == baseline["final_event_seal"], "Final-event seal changed")
    require(candidate["training"]["epochs"] == 30, "Epoch count changed")
    require(candidate["training"]["seed"] == 17, "Screen seed changed")
    require(candidate["training"]["batch"] == 16, "Batch changed")
    require(candidate["training"]["amp"] is False, "AMP changed")
    require(
        all(float(value) == 0.0 for value in candidate["training"]["augmentation"].values()),
        "Augmentation entered phase 10",
    )
    expected_size = 160 if variant_name == "resolution_160" else 96
    require(candidate["training"]["imgsz"] == expected_size, "Input size changed")
    if variant_name == "margin_10":
        require(
            candidate["training"]["imgsz"] == baseline["training"]["imgsz"],
            "Margin comparison also changed resolution",
        )
    require(
        candidate["expected_effective_assignment_sha256"]
        == screen["expected_effective_assignment_sha256"],
        "Effective assignment changed",
    )


def validate_variant(
    screen: dict[str, Any], variant_name: str
) -> tuple[dict[str, Any], list[dict[str, str]], dict[str, Any], dict[str, Any]]:
    run_config = build_run_config(screen, variant_name)
    rows, input_audit = yolo_baseline.validate_inputs(run_config)
    environment = yolo_baseline.environment_record(run_config)
    yolo_baseline.validate_environment(run_config, environment)
    require(input_audit["total"] == 3242, "Full effective population was not used")
    require(input_audit["counts"] == {"TRAIN": 2270, "VALIDATION": 972}, "Split changed")
    require(input_audit["zero_augmentation"], "Augmentation entered the screen")
    require(
        input_audit["final_event_audit"]["sealed_references"] == 0,
        "Final-event reference entered the screen",
    )
    require(
        input_audit["source_data_reads_from_final_event"] == 0,
        "Final-event source was read",
    )
    return run_config, rows, input_audit, environment


def timing_band(projected_minutes: float, screen: dict[str, Any]) -> str:
    lower, upper = screen["resolution_audit"]["approval_band_minutes"]
    if projected_minutes < lower:
        return "WITHIN_TARGET"
    if projected_minutes <= upper:
        return "REQUIRES_MIGUEL_APPROVAL_BEFORE_FULL_RUN"
    return "HARD_STOP_ABOVE_FOUR_HOURS"


def next_timing_root(screen: dict[str, Any], variant_name: str) -> Path:
    parent = (
        project_path(screen["output_root"])
        / "full_conditions_timing"
        / variant_name
    )
    index = 1
    while (parent / f"repeat_{index:02d}").exists():
        index += 1
    return parent / f"repeat_{index:02d}"


def run_timing_repeat(
    screen: dict[str, Any], variant_name: str
) -> dict[str, Any]:
    run_config, _rows, input_audit, environment = validate_variant(
        screen, variant_name
    )
    output_root = next_timing_root(screen, variant_name)
    timing_config = copy.deepcopy(run_config)
    timing_config["training"]["epochs"] = 1
    timing_config["training"]["run_name"] = (
        f"{run_config['experiment_id']}__full_conditions_timing__seed17"
    )
    timing_config["output_root"] = str(output_root)
    timing_config["phase10_screen"]["decision_label"] = "TIMING ONLY"
    timing_config["phase10_screen"]["keep_or_definitive_reject_allowed"] = False
    output_root.mkdir(parents=True)
    yolo_baseline.write_json(output_root / "input_audit.json", input_audit)
    yolo_baseline.write_json(output_root / "resolved_phase10_timing_config.json", timing_config)
    yolo_baseline.write_json(output_root / "environment.json", environment)
    training = yolo_baseline.run_training(timing_config, output_root, input_audit)
    result_rows = yolo_baseline.normalized_results(
        Path(training["results_csv"]), expected_epochs=1
    )
    measured_seconds = float(result_rows[0]["time"])
    projected_minutes = measured_seconds * 30.0 / 60.0
    result = {
        "phase": 10,
        "status": "PASS",
        "variant_name": variant_name,
        "experiment_id": run_config["experiment_id"],
        "seed": 17,
        "purpose": "repeat timing under full-run checkpoint conditions",
        "metrics_used_for_scientific_selection": False,
        "model_metrics_prohibited": True,
        "complete_timing_epochs": 1,
        "measured_epoch_seconds_including_validation_and_checkpoint": measured_seconds,
        "projected_30_epoch_minutes": projected_minutes,
        "time_band": timing_band(projected_minutes, screen),
        "training_completion": training,
        "checks": {
            "same_initial_weights": True,
            "same_seed_17": True,
            "same_full_population": input_audit["total"] == 3242,
            "one_epoch_only": training["epochs_completed"] == 1,
            "checkpoint_written": training["epoch_checkpoint_count"] == 1,
            "zero_augmentation": training["zero_augmentation"],
            "zero_final_event_references": input_audit["final_event_audit"][
                "sealed_references"
            ]
            == 0,
            "zero_final_event_source_reads": input_audit[
                "source_data_reads_from_final_event"
            ]
            == 0,
        },
    }
    require(all(result["checks"].values()), "A full-conditions timing check failed")
    yolo_baseline.write_json(output_root / "result.json", result)
    logger.info(
        json.dumps(
            {
                "status": "PASS",
                "variant": variant_name,
                "projected_30_epoch_minutes": projected_minutes,
                "time_band": result["time_band"],
            },
            sort_keys=True,
        ),
        extra={"flush": True},
    )
    return result


def require_execution_approval(screen: dict[str, Any], variant_name: str) -> None:
    require(
        screen["status"] == "APPROVED_INITIAL_SCREEN",
        "Phase 10 is complete; new phase-10 execution is blocked",
    )
    execution_gate = screen["execution_gate"]
    require(
        execution_gate["status"] == "APPROVED",
        "Full phase-10 execution requires Miguel's updated time approval",
    )
    require(
        variant_name in execution_gate.get("approved_variants", []),
        f"Full execution of {variant_name} is outside Miguel's approval scope",
    )


def run_variant(
    screen: dict[str, Any], variant_name: str, stage: str = "all"
) -> dict[str, Any]:
    if stage != "validate":
        require_execution_approval(screen, variant_name)
    if stage == "timing":
        return run_timing_repeat(screen, variant_name)
    run_config, rows, input_audit, environment = validate_variant(screen, variant_name)
    output_root = project_path(run_config["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    yolo_baseline.write_json(output_root / "input_audit.json", input_audit)
    yolo_baseline.write_json(output_root / "resolved_phase10_config.json", run_config)
    yolo_baseline.write_json(output_root / "phase10_screen_snapshot.json", screen)
    yolo_baseline.write_json(output_root / "environment.json", environment)
    if stage == "validate":
        return {
            "status": "PASS",
            "variant_name": variant_name,
            "experiment_id": run_config["experiment_id"],
            "phase10_screen": copy.deepcopy(run_config["phase10_screen"]),
            "input_audit": input_audit,
            "environment": environment,
        }
    training = yolo_baseline.run_training(run_config, output_root, input_audit)
    if stage == "train":
        return training
    summary = yolo_baseline.run_evaluation(
        run_config, output_root, rows, input_audit, training
    )
    summary["phase10_screen"] = copy.deepcopy(run_config["phase10_screen"])
    summary["phase10_screen"]["run_completed"] = True
    summary["phase10_screen"]["next_action"] = (
        "Review with Miguel and decide whether to authorize Y8-UAV-M10 seed 17; "
        "do not run seeds 29/43 or phase 11"
    )
    yolo_baseline.write_json(output_root / "summary.json", summary)
    report_root = project_path(run_config["sanitized_report_root"])
    yolo_baseline.write_json(report_root / "summary.json", yolo_baseline.sanitized_summary(summary))
    return summary


def run(config_path: Path, variant_name: str, stage: str) -> dict[str, Any]:
    screen = load_screen_config(config_path)
    names = APPROVED_VARIANTS if variant_name == "all" else (variant_name,)
    results = {name: run_variant(screen, name, stage) for name in names}
    return {
        "status": "PASS",
        "stage": stage,
        "variants": {
            name: {
                "status": result["status"],
                "experiment_id": result.get("experiment_id"),
                "phase10_decision": result.get("phase10_screen", {}).get(
                    "decision_label"
                ),
            }
            for name, result in results.items()
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--variant", choices=(*APPROVED_VARIANTS, "all"), default="all"
    )
    parser.add_argument(
        "--stage",
        choices=("validate", "timing", "train", "evaluate", "all"),
        default="all",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.stage == "evaluate":
        screen = load_screen_config(args.config)
        names = APPROVED_VARIANTS if args.variant == "all" else (args.variant,)
        for name in names:
            run_config = build_run_config(screen, name)
            require(
                (project_path(run_config["output_root"]) / "training_complete.json").is_file(),
                f"Evaluation requires completed training: {name}",
            )
    stage = "all" if args.stage == "evaluate" else args.stage
    result = run(args.config, args.variant, stage)
    logger.info(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
