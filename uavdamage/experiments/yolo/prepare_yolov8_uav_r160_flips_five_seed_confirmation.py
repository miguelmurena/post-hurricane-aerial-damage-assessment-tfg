#!/usr/bin/env python3
"""Validate the no-training preparation for paired R160/flips seeds 59 and 71."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import statistics
import subprocess
from pathlib import Path
from typing import Any, Mapping, Sequence

from uavdamage._logging import get_logger
from uavdamage._paths import ROOT
from uavdamage.experiments.yolo import run_yolov8_uav_phase9_baseline as yolo_baseline
from uavdamage.experiments.yolo.confirmation.yolov8_uav_advisor_augmentations import (
    PROTOCOL_VERSION,
    validate_profile,
)

logger = get_logger(__name__)

shared = yolo_baseline  # Historical module alias.


DEFAULT_CONFIG = ROOT / "configs/yolov8_uav_r160_flips_five_seed_confirmation.json"
BASELINE_CONFIG = ROOT / "configs/yolov8_uav_phase9_baseline.json"
NEW_SEEDS = (59, 71)
CONDITIONS = ("Y8-UAV-B00", "Y8-UAV-R160", "Y8-UAV-A01-FLIPS-HV-R160")
T_CRITICAL_95_DF4 = 2.776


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


def active_branch() -> str:
    completed = subprocess.run(
        ["git", "branch", "--show-current"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def load_preparation_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    require(active_branch() == "miguel/uav-preprocessing", "Wrong active Git branch")
    require(config["phase"] == 12, "Unexpected confirmation phase")
    require(config["status"] == "PREPARED_NO_TRAINING_AUTHORIZED", "Preparation status changed")
    require(config["protocol_id"] == "Y8-UAV-PROTOCOL-v1", "Protocol changed")
    require(config["transform_protocol_version"] == PROTOCOL_VERSION, "Transform protocol changed")
    require(tuple(config["new_seeds"]) == NEW_SEEDS, "Confirmation seeds changed")
    require(tuple(config["conditions"]) == CONDITIONS, "Confirmation conditions changed")
    require(config["scientific_training_authorized"] is False, "Training entered preparation scope")
    require(config["timing_epoch_authorized"] is False, "Timing entered preparation scope")
    require(config["model_loading_authorized"] is False, "Model loading entered preparation scope")
    require(config["final_event_access_authorized"] is False, "Final event entered preparation scope")
    require(config["split_rebuild_or_remap_authorized"] is False, "Frozen split changed")
    require(
        config["training_if_separately_authorized"]["current_block_epochs"] == 0, "Preparation contains epochs"
    )
    require(
        config["training_if_separately_authorized"]["current_block_models_loaded"] == 0,
        "Preparation contains a model load",
    )
    require(
        config["confirmation_rule"]["paired_interval"].startswith("two-sided 95% Student t"),
        "Paired interval changed",
    )
    return config


def validate_frozen_evidence(config: Mapping[str, Any]) -> None:
    for evidence in config["frozen_prior_evidence"]:
        path = project_path(evidence["path"])
        require(path.is_file(), f"Frozen evidence is missing: {evidence['path']}")
        require(sha256_file(path) == evidence["sha256"], f"Frozen evidence changed: {evidence['path']}")
    for condition, seeds in config["existing_seed_summaries"].items():
        for seed, (relative, expected_sha256) in seeds.items():
            path = project_path(relative)
            require(path.is_file(), f"Existing {condition} seed-{seed} summary is missing")
            require(sha256_file(path) == expected_sha256, f"Existing {condition} seed-{seed} summary changed")


def validate_confirmation_flips_profile(
    profile: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate a future-seed profile without changing the frozen phase-11 module."""

    value = dict(profile)
    require(value.get("seed") in NEW_SEEDS, "Flips confirmation seed changed")
    historical_equivalent = copy.deepcopy(value)
    historical_equivalent["seed"] = 17
    validate_profile(historical_equivalent)
    return value


def _apply_common_confirmation_fields(
    run: dict[str, Any], config: Mapping[str, Any], condition: str, seed: int
) -> None:
    run.pop("completion", None)
    # Keep the frozen custom-loader implementation tag at phase 11. The
    # enclosing gate below records that this is phase-12 confirmation work.
    run["phase"] = 11
    run["status"] = "PREPARED_NOT_AUTHORIZED"
    run["training"]["epochs"] = 30
    run["training"]["seed"] = seed
    run["training"]["batch"] = 16
    run["training"]["amp"] = False
    run["training"]["deterministic"] = True
    run["training"]["patience"] = 0
    run["training"]["save_period"] = 1
    run["phase12_confirmation"] = {
        "preparation_id": config["preparation_id"],
        "condition": condition,
        "seed": seed,
        "scientific_training_authorized": False,
        "model_loading_authorized": False,
        "metrics_authorized": False,
        "repeat_authorized": False,
        "final_event_access_authorized": False,
        "claim_boundary": config["datasets"]["interpretation_boundary"],
    }


def build_run_config(config: Mapping[str, Any], condition: str, seed: int) -> dict[str, Any]:
    require(condition in CONDITIONS, f"Unregistered confirmation condition: {condition}")
    require(seed in NEW_SEEDS, f"Unregistered confirmation seed: {seed}")
    baseline = yolo_baseline.load_config(BASELINE_CONFIG)
    run = copy.deepcopy(baseline)
    artifacts = config["future_artifacts"][str(seed)]
    counts = copy.deepcopy(config["datasets"]["expected_counts"])

    if condition == "Y8-UAV-B00":
        run_id = f"Y8-UAV-B00__baseline_no_augmentation__seed{seed}"
        run["experiment_id"] = condition
        run["dataset_id"] = config["datasets"]["b00"]["dataset_id"]
        run["dataset_summary"] = config["datasets"]["b00"]["dataset_summary"]
        run["expected_dataset_summary_sha256"] = config["datasets"]["b00"]["expected_dataset_summary_sha256"]
        run["dataset_yaml"] = config["datasets"]["b00"]["dataset_yaml"]
        run["expected_dataset_yaml_sha256"] = config["datasets"]["b00"]["expected_dataset_yaml_sha256"]
        run["materialized_manifest"] = config["datasets"]["b00"]["materialized_manifest"]
        run["expected_materialized_manifest_sha256"] = config["datasets"]["b00"][
            "expected_materialized_manifest_sha256"
        ]
        run["expected_effective_assignment_sha256"] = config["datasets"]["expected_effective_assignment_sha256"]
        run["expected_counts"] = counts
        run["output_root"] = artifacts["b00_output"]
        run["sanitized_report_root"] = artifacts["b00_report"]
        run["training"]["imgsz"] = 96
    else:
        dataset = config["datasets"]["r160"]
        run["dataset_id"] = dataset["dataset_id"]
        run["dataset_summary"] = dataset["dataset_summary"]
        run["expected_dataset_summary_sha256"] = dataset["expected_dataset_summary_sha256"]
        run["dataset_yaml"] = dataset["dataset_yaml"]
        run["expected_dataset_yaml_sha256"] = dataset["expected_dataset_yaml_sha256"]
        run["materialized_manifest"] = dataset["materialized_manifest"]
        run["expected_dataset_sha256"] = dataset["expected_dataset_sha256"]
        run["expected_materialized_manifest_sha256"] = dataset["expected_materialized_manifest_sha256"]
        run["expected_effective_assignment_sha256"] = config["datasets"]["expected_effective_assignment_sha256"]
        run["expected_counts"] = counts
        run["training"]["imgsz"] = 160
        if condition == "Y8-UAV-R160":
            run_id = f"Y8-UAV-R160__resolution_160__seed{seed}"
            run["experiment_id"] = condition
            run["output_root"] = artifacts["r160_output"]
            run["sanitized_report_root"] = artifacts["r160_report"]
        else:
            run_id = f"Y8-UAV-A01-FLIPS-HV-R160__flips_hv__seed{seed}"
            run["experiment_id"] = condition
            run["output_root"] = artifacts["flips_output"]
            run["sanitized_report_root"] = artifacts["flips_report"]
            profile = copy.deepcopy(config["flips_profile_template"])
            profile["seed"] = seed
            validate_confirmation_flips_profile(profile)
            run["phase11_augmentation"] = profile

    run["run_id"] = run_id
    run["training"]["run_name"] = run_id
    _apply_common_confirmation_fields(run, config, condition, seed)
    validate_run_config(config, condition, seed, baseline, run)
    return run


def validate_run_config(
    config: Mapping[str, Any],
    condition: str,
    seed: int,
    baseline: Mapping[str, Any],
    run: Mapping[str, Any],
) -> None:
    for key in ("weights", "environment", "evaluation", "final_event_seal", "protocol_id"):
        require(run[key] == baseline[key], f"Frozen setting changed: {key}")
    training = run["training"]
    require(training["epochs"] == 30, "Epoch budget changed")
    require(training["seed"] == seed, "Seed changed")
    require(training["batch"] == 16, "Batch changed")
    require(training["amp"] is False, "AMP changed")
    require(training["deterministic"] is True, "Determinism changed")
    require(training["patience"] == 0, "Early stopping entered confirmation")
    require(training["save_period"] == 1, "Checkpoint schedule changed")
    require(
        all(float(value) == 0.0 for value in training["augmentation"].values()),
        "Default augmentation entered confirmation",
    )
    require(training["imgsz"] == (96 if condition == "Y8-UAV-B00" else 160), "Input size changed")
    require(run["expected_counts"] == config["datasets"]["expected_counts"], "Population changed")
    gate = run["phase12_confirmation"]
    require(gate["scientific_training_authorized"] is False, "Run config authorized training")
    require(gate["model_loading_authorized"] is False, "Run config authorized model loading")
    require(gate["metrics_authorized"] is False, "Run config authorized metrics")
    require(gate["final_event_access_authorized"] is False, "Run config authorized final event")
    if condition == "Y8-UAV-A01-FLIPS-HV-R160":
        require(run["phase11_augmentation"]["seed"] == seed, "Flips seed changed")
        require(
            validate_confirmation_flips_profile(run["phase11_augmentation"]) == run["phase11_augmentation"],
            "Confirmation flips profile changed",
        )
    else:
        require("phase11_augmentation" not in run, "Custom augmentation entered a control")


def validate_future_locations_empty(config: Mapping[str, Any]) -> None:
    for seed in NEW_SEEDS:
        artifacts = config["future_artifacts"][str(seed)]
        for key, relative in artifacts.items():
            path = project_path(relative)
            require(not path.exists(), f"Future artifact already exists ({seed} {key}): {relative}")
    for key in ("r160_five_seed_report", "flips_five_seed_report"):
        path = project_path(config["future_artifacts"][key])
        require(not path.exists(), f"Future confirmation report already exists: {path}")


def validate_preparation(config: Mapping[str, Any]) -> dict[str, Any]:
    validate_frozen_evidence(config)
    validate_future_locations_empty(config)
    runs: list[dict[str, Any]] = []
    for seed in NEW_SEEDS:
        for condition in CONDITIONS:
            run = build_run_config(config, condition, seed)
            rows, audit = yolo_baseline.validate_inputs(run)
            environment = yolo_baseline.environment_record(run)
            yolo_baseline.validate_environment(run, environment)
            require(len(rows) == 3242, "Full frozen population was not selected")
            require(audit["counts"] == {"TRAIN": 2270, "VALIDATION": 972}, "Frozen roles changed")
            dataset_key = "b00" if condition == "Y8-UAV-B00" else "r160"
            dataset = config["datasets"][dataset_key]
            require(
                audit["dataset_summary_sha256"]
                == dataset["expected_dataset_summary_sha256"],
                f"{condition} dataset summary changed",
            )
            require(
                audit["dataset_yaml_sha256"]
                == dataset["expected_dataset_yaml_sha256"],
                f"{condition} dataset YAML changed",
            )
            require(
                audit["materialized_manifest_sha256"]
                == dataset["expected_materialized_manifest_sha256"],
                f"{condition} materialized manifest changed",
            )
            require(audit["final_event_audit"]["sealed_references"] == 0, "Final event entered preparation")
            require(audit["source_data_reads_from_final_event"] == 0, "Final-event source was read")
            runs.append({
                "condition": condition,
                "seed": seed,
                "run_id": run["run_id"],
                "samples": audit["total"],
                "train": audit["counts"]["TRAIN"],
                "validation": audit["counts"]["VALIDATION"],
            })
    return {
        "status": "PASS_PREPARED_NO_TRAINING",
        "preparation_id": config["preparation_id"],
        "runs_prepared": len(runs),
        "runs": runs,
        "models_loaded": 0,
        "epochs_started": 0,
        "candidate_metrics_computed": 0,
        "laura_references": 0,
        "laura_source_reads": 0,
        "scientific_training_authorized": False,
        "next_gate": config["next_gate"],
    }


def paired_t_interval_95(values: Sequence[float]) -> dict[str, float]:
    require(len(values) == 5, "The final paired interval requires exactly five seeds")
    mean = statistics.fmean(values)
    standard_deviation = statistics.stdev(values)
    half_width = T_CRITICAL_95_DF4 * standard_deviation / math.sqrt(5)
    return {
        "mean": mean,
        "standard_deviation": standard_deviation,
        "ci95_low": mean - half_width,
        "ci95_high": mean + half_width,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--stage", choices=("validate",), default="validate")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_preparation_config(args.config.resolve())
    result = validate_preparation(config)
    logger.info("R160_FLIPS_FIVE_SEED_PREPARATION_BEGIN")
    logger.info(json.dumps(result, indent=2, sort_keys=True))
    logger.info("R160_FLIPS_FIVE_SEED_PREPARATION_END")


if __name__ == "__main__":
    main()
