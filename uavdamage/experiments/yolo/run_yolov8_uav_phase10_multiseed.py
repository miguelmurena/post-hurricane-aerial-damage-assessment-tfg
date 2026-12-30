#!/usr/bin/env python3
"""Run the approved paired seed-29/43 phase-10 YOLOv8 UAV screen."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

from uavdamage._logging import get_logger
from uavdamage._paths import ROOT
from uavdamage.experiments.yolo import run_yolov8_uav_phase9_baseline as yolo_baseline
from uavdamage.experiments.yolo import run_yolov8_uav_phase10_screen as screen_runner

logger = get_logger(__name__)

shared = yolo_baseline  # Historical module alias.


DEFAULT_CONFIG = ROOT / "configs/yolov8_uav_phase10.json"
APPROVED_SEEDS = (29, 43)
EXPERIMENTS = ("baseline", "resolution_160", "margin_10")


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def load_closure_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    screen = screen_runner.load_screen_config(path)
    approved = screen["approved_screen"]
    require(
        approved.get("closure_authorized_by_miguel_on") == "2026-08-10",
        "The recommended phase-10 closure is not authorized",
    )
    require(
        approved["later_paired_seeds_if_approved"] == [17, 29, 43],
        "The approved paired seed set changed",
    )
    require(
        screen["execution_gate"]["status"] == "APPROVED",
        "The phase-10 execution gate is not approved",
    )
    return screen


def build_run_config(
    screen: dict[str, Any], experiment: str, seed: int
) -> dict[str, Any]:
    require(experiment in EXPERIMENTS, f"Unapproved experiment: {experiment}")
    require(seed in APPROVED_SEEDS, f"Unapproved expansion seed: {seed}")
    baseline = yolo_baseline.load_config(project_path(screen["baseline_config"]))

    if experiment == "baseline":
        config = copy.deepcopy(baseline)
        variant_slug = "baseline_no_augmentation"
        variant_name = "baseline"
        changed_variable = "none; paired seed control"
    else:
        config = screen_runner.build_run_config(screen, experiment)
        variant = screen["full_screen_runs"][experiment]
        variant_slug = "resolution_160" if experiment == "resolution_160" else "margin_10pct"
        variant_name = experiment
        changed_variable = variant["changed_variable"]

    run_id = f"{config['experiment_id']}__{variant_slug}__seed{seed}"
    config.update(
        {
            "phase": 10,
            "status": "IN_PROGRESS",
            "run_id": run_id,
            "output_root": f"outputs/yolov8_uav/{config['experiment_id']}/{run_id}",
            "sanitized_report_root": (
                f"reports/yolov8_uav/{config['experiment_id']}/seed{seed}"
            ),
            "phase10_screen": {
                "variant_name": variant_name,
                "changed_variable": changed_variable,
                "baseline_experiment_id": screen["baseline_experiment_id"],
                "screen_design": "paired seeds 17, 29, and 43",
                "seed": seed,
                "decision_label": "PAIRED SCREEN IN PROGRESS",
                "keep_or_definitive_reject_allowed": True,
                "closure_authorized_by_miguel_on": approved_date(screen),
            },
        }
    )
    config.pop("completion", None)
    config["training"]["seed"] = seed
    config["training"]["run_name"] = run_id
    validate_controlled_config(screen, baseline, config, experiment, seed)
    return config


def approved_date(screen: dict[str, Any]) -> str:
    return str(screen["approved_screen"]["closure_authorized_by_miguel_on"])


def validate_controlled_config(
    screen: dict[str, Any],
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    experiment: str,
    seed: int,
) -> None:
    require(candidate["protocol_id"] == baseline["protocol_id"], "Protocol changed")
    require(candidate["weights"] == baseline["weights"], "Initial weights changed")
    require(candidate["environment"] == baseline["environment"], "Environment changed")
    require(candidate["evaluation"] == baseline["evaluation"], "Evaluation rule changed")
    require(candidate["expected_counts"] == baseline["expected_counts"], "Population changed")
    require(candidate["final_event_seal"] == baseline["final_event_seal"], "Final-event seal changed")
    require(candidate["training"]["epochs"] == 30, "Epoch count changed")
    require(candidate["training"]["seed"] == seed, "Paired seed changed")
    require(candidate["training"]["batch"] == 16, "Batch changed")
    require(candidate["training"]["amp"] is False, "AMP changed")
    require(
        all(float(value) == 0.0 for value in candidate["training"]["augmentation"].values()),
        "Augmentation entered phase 10",
    )
    expected_size = 160 if experiment == "resolution_160" else 96
    require(candidate["training"]["imgsz"] == expected_size, "Input size changed")
    require(
        candidate["expected_effective_assignment_sha256"]
        == screen["expected_effective_assignment_sha256"],
        "Effective assignment changed",
    )


def validate_run(
    screen: dict[str, Any], experiment: str, seed: int
) -> tuple[dict[str, Any], list[dict[str, str]], dict[str, Any], dict[str, Any]]:
    config = build_run_config(screen, experiment, seed)
    rows, input_audit = yolo_baseline.validate_inputs(config)
    environment = yolo_baseline.environment_record(config)
    yolo_baseline.validate_environment(config, environment)
    require(input_audit["total"] == 3242, "Full effective population was not used")
    require(input_audit["counts"] == {"TRAIN": 2270, "VALIDATION": 972}, "Split changed")
    require(input_audit["zero_augmentation"], "Augmentation entered the paired screen")
    require(
        input_audit["final_event_audit"]["sealed_references"] == 0,
        "Final-event reference entered the paired screen",
    )
    require(
        input_audit["source_data_reads_from_final_event"] == 0,
        "Final-event source was read",
    )
    return config, rows, input_audit, environment


def completed_training(output_root: Path) -> dict[str, Any] | None:
    path = output_root / "training_complete.json"
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    require(payload.get("status") == "PASS", "Completed training record is not PASS")
    require(payload.get("epochs_completed") == 30, "Completed training has the wrong epoch count")
    require(payload.get("epoch_checkpoint_count") == 30, "Completed training has missing checkpoints")
    return payload


def run_one(
    screen: dict[str, Any], experiment: str, seed: int, stage: str
) -> dict[str, Any]:
    config, rows, input_audit, environment = validate_run(screen, experiment, seed)
    if stage == "validate":
        return {"status": "PASS", "experiment": experiment, "seed": seed}
    output_root = project_path(config["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    yolo_baseline.write_json(output_root / "input_audit.json", input_audit)
    yolo_baseline.write_json(output_root / "resolved_phase10_multiseed_config.json", config)
    yolo_baseline.write_json(output_root / "environment.json", environment)

    existing_summary = output_root / "summary.json"
    if existing_summary.is_file():
        summary = json.loads(existing_summary.read_text(encoding="utf-8"))
        require(summary.get("status") == "COMPLETE", "Existing summary is not complete")
        logger.info(f"PASS reused complete {experiment} seed {seed}", extra={"flush": True})
        return summary

    training = completed_training(output_root)
    if training is None:
        training = yolo_baseline.run_training(config, output_root, input_audit)
    else:
        logger.info(f"PASS reused completed training for {experiment} seed {seed}", extra={"flush": True})
    if stage == "train":
        return training

    summary = yolo_baseline.run_evaluation(config, output_root, rows, input_audit, training)
    summary["phase10_screen"] = copy.deepcopy(config["phase10_screen"])
    summary["phase10_screen"]["run_completed"] = True
    yolo_baseline.write_json(output_root / "summary.json", summary)
    report_root = project_path(config["sanitized_report_root"])
    yolo_baseline.write_json(report_root / "summary.json", yolo_baseline.sanitized_summary(summary))
    return summary


def parse_csv_choices(value: str, allowed: tuple[str, ...], label: str) -> tuple[str, ...]:
    if value == "all":
        return allowed
    selected = tuple(item.strip() for item in value.split(",") if item.strip())
    require(bool(selected), f"At least one {label} is required")
    require(len(set(selected)) == len(selected), f"Duplicate {label}")
    require(all(item in allowed for item in selected), f"Unapproved {label}")
    return selected


def parse_seed_csv(value: str) -> tuple[int, ...]:
    if value == "all":
        return APPROVED_SEEDS
    seeds = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    require(bool(seeds), "At least one seed is required")
    require(len(set(seeds)) == len(seeds), "Duplicate seed")
    require(all(seed in APPROVED_SEEDS for seed in seeds), "Unapproved expansion seed")
    return seeds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--experiments", default="all")
    parser.add_argument("--seeds", default="all")
    parser.add_argument(
        "--stage", choices=("validate", "train", "all"), default="all"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    screen = load_closure_config(args.config)
    experiments = parse_csv_choices(args.experiments, EXPERIMENTS, "experiment")
    seeds = parse_seed_csv(args.seeds)
    if args.stage != "validate":
        require(
            screen["status"] == "APPROVED_INITIAL_SCREEN",
            "Phase 10 is complete; new paired execution is blocked",
        )
    results: list[dict[str, Any]] = []
    for seed in seeds:
        for experiment in experiments:
            logger.info(f"START paired phase-10 {experiment} seed {seed}", extra={"flush": True})
            result = run_one(screen, experiment, seed, args.stage)
            results.append(
                {
                    "experiment": experiment,
                    "seed": seed,
                    "status": result["status"],
                }
            )
    logger.info(json.dumps({"status": "PASS", "runs": results}, sort_keys=True))


if __name__ == "__main__":
    main()
