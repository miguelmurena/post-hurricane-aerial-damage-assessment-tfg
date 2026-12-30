#!/usr/bin/env python3
"""No-training audit for Y8-UAV-COMBO-M125-R160.

Two stages, both of which must PASS before any epoch is allowed:

``static``  reads the materialized dataset on disk and proves that it is the
            same population, the same split and the same identities as the
            frozen baseline, that the only geometric difference against the
            control is the 12.5 percent context margin, and that the sealed
            final event is absent.

``loader``  builds the real training configuration that the trainer would
            consume and proves that it resolves to that audited dataset, at
            160 pixels, with zero augmentation and no phase-11 transform bound.

Neither stage trains, loads weights, or produces model metrics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from uavdamage._logging import get_logger
from uavdamage._paths import ROOT
from uavdamage.experiments.yolo import run_yolov8_uav_phase9_baseline as yolo_baseline
from uavdamage.validity.validate_yolov8_uav_final_event_seal import audit_manifest, load_seal

logger = get_logger(__name__)

shared = yolo_baseline  # Historical module alias.


DEFAULT_CONFIG = ROOT / "configs/yolov8_uav_phase11_p06_combo_m125_r160.json"
CANDIDATE_ID = "Y8-UAV-COMBO-M125-R160"
CONTROL_SUMMARY = ROOT / "outputs/local_context/yolov8_uav_phase10/resolution_160/summary.json"
BASELINE_SUMMARY = ROOT / "outputs/local_context/yolov8_uav_phase7_dataset/summary.json"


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


def load_candidate(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    require(config["candidate_id"] == CANDIDATE_ID, "This audit only serves the combo candidate")
    require(config["phase"] == 11, "Unexpected phase")
    require(config["control"] == "Y8-UAV-R160", "The combo control must remain R160")
    require(config["dataset"]["materialized"] is True, "Materialize the combo dataset first")
    require(
        config["dataset"]["expected_dataset_sha256"],
        "The candidate config has no registered dataset fingerprint",
    )
    require(config["scientific_training_authorized"] is False, "Scientific training entered the audit")
    require(config["candidate_metrics_may_be_viewed"] is False, "Candidate metrics may not be viewed")
    return config


def _check_combo_geometry(rows, control_by_id):
    """Verify the paired control rows and count changes in crop and polygon size."""
    for row in rows:
        require(row["augmentation_applied"] == "False", "Augmented sample entered the combo")
        require(row["dark_rgb_validity_used"] == "False", "Dark-RGB validity reappeared")
        require(row["global_auto_contrast_applied"] == "False", "Rejected auto-contrast reappeared")
        require(row["median_3x3_applied"] == "False", "Rejected median denoising reappeared")
        require(int(row["width"]) == 160 and int(row["height"]) == 160, "Combo canvas is not 160x160")
        require(
            float(row["context_margin_fraction"]) == 0.125,
            "A combo row does not carry the 12.5 percent margin",
        )

    larger_crops = sum(
        1
        for row in rows
        if int(row["source_crop_width"]) > int(control_by_id[row["sample_id"]]["source_crop_width"])
        or int(row["source_crop_height"]) > int(control_by_id[row["sample_id"]]["source_crop_height"])
    )
    require(
        larger_crops >= int(0.95 * len(rows)),
        "The margin did not enlarge the source crop for almost every building",
    )
    smaller_polygon = sum(
        1
        for row in rows
        if float(row["polygon_area_fraction"])
        < float(control_by_id[row["sample_id"]]["polygon_area_fraction"])
    )
    require(
        smaller_polygon >= int(0.95 * len(rows)),
        "The margin did not shrink the building inside the canvas, so it was not applied",
    )
    return larger_crops, smaller_polygon


def static_audit(config: dict[str, Any]) -> dict[str, Any]:
    summary_path = project_path(config["dataset"]["dataset_summary"])
    manifest_path = project_path(config["dataset"]["materialized_manifest"])
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    require(summary["status"] == "PASS", "The combo dataset summary is not PASS")
    require(all(summary["checks"].values()), "A combo dataset check is no longer passing")
    require(
        summary["core_dataset_fingerprint_sha256"] == config["dataset"]["expected_dataset_sha256"],
        "The combo dataset fingerprint changed after registration",
    )
    require(
        sha256_file(manifest_path) == config["dataset"]["expected_materialized_manifest_sha256"],
        "The combo materialized manifest changed after registration",
    )

    baseline = json.loads(BASELINE_SUMMARY.read_text(encoding="utf-8"))
    control = json.loads(CONTROL_SUMMARY.read_text(encoding="utf-8"))
    require(
        summary["effective_assignment_fingerprint_sha256"]
        == baseline["effective_assignment_fingerprint_sha256"]
        == control["effective_assignment_fingerprint_sha256"],
        "The combo does not share the frozen train/validation assignment",
    )
    require(
        summary["core_dataset_fingerprint_sha256"] != control["core_dataset_fingerprint_sha256"],
        "The combo dataset is byte-identical to its control, so the margin was not applied",
    )

    rows = yolo_baseline.read_csv(manifest_path)
    expected = config["dataset"]["expected_counts"]
    counts = Counter(row["future_split"] for row in rows)
    require(len(rows) == expected["total"], "Unexpected combo row count")
    require(
        counts == {"TRAIN": expected["train"], "VALIDATION": expected["validation"]},
        "Unexpected combo split counts",
    )
    require(
        len({row["source_file"] for row in rows}) == expected["sources"],
        "Unexpected combo source count",
    )

    control_rows = yolo_baseline.read_csv(
        project_path("outputs/local_context/yolov8_uav_phase10/resolution_160/materialized_manifest.csv")
    )
    require(
        sorted(row["sample_id"] for row in rows)
        == sorted(row["sample_id"] for row in control_rows),
        "The combo and its control do not carry the same identities",
    )
    control_by_id = {row["sample_id"]: row for row in control_rows}
    require(
        all(row["future_split"] == control_by_id[row["sample_id"]]["future_split"] for row in rows),
        "The combo moved a building between train and validation",
    )
    require(
        all(row["class_id"] == control_by_id[row["sample_id"]]["class_id"] for row in rows),
        "The combo changed a class label",
    )

    larger_crops, smaller_polygon = _check_combo_geometry(rows, control_by_id)

    train_ids = {row["sample_id"] for row in rows if row["future_split"] == "TRAIN"}
    validation_ids = {row["sample_id"] for row in rows if row["future_split"] == "VALIDATION"}
    for field in ("sample_id", "building_group_id", "split_group_id"):
        train_field = {row[field] for row in rows if row["future_split"] == "TRAIN"}
        validation_field = {row[field] for row in rows if row["future_split"] == "VALIDATION"}
        require(not train_field & validation_field, f"Train/validation leakage in {field}")

    seal, rules = load_seal(project_path("configs/yolov8_uav_final_event_seal.json"))
    final_event_audit = audit_manifest(manifest_path, rules)
    require(final_event_audit["sealed_references"] == 0, "Final event entered the combo dataset")

    mean_canvas = {
        role: summary["geometry_by_role"][role]["mean_polygon_canvas_fraction"]
        for role in ("TRAIN", "VALIDATION")
    }
    control_canvas = {
        role: control["geometry_by_role"][role]["mean_polygon_canvas_fraction"]
        for role in ("TRAIN", "VALIDATION")
    }

    return {
        "status": "PASS_NO_TRAINING_GATES_NEEDS_TIMING_EPOCH_AUTHORIZATION",
        "candidate_id": CANDIDATE_ID,
        "control": "Y8-UAV-R160",
        "stage": "static",
        "epochs_started": 0,
        "model_weights_loaded": False,
        "context_margin_fraction": 0.125,
        "input_size": 160,
        "total_rows": len(rows),
        "counts": dict(counts),
        "train_ids": len(train_ids),
        "validation_ids": len(validation_ids),
        "shares_frozen_effective_assignment": True,
        "identities_match_control": True,
        "rows_with_larger_source_crop_than_control": larger_crops,
        "rows_with_smaller_polygon_canvas_fraction_than_control": smaller_polygon,
        "mean_polygon_canvas_fraction_combo": mean_canvas,
        "mean_polygon_canvas_fraction_control": control_canvas,
        "final_event_seal_id": seal["seal_id"],
        "laura_references": final_event_audit["sealed_references"],
        "dataset_fingerprint_sha256": summary["core_dataset_fingerprint_sha256"],
        "materialized_manifest_sha256": summary["materialized_manifest_sha256"],
        "checks": {
            "same_3242_identities_as_control": True,
            "same_train_validation_roles_as_control": True,
            "same_class_labels_as_control": True,
            "canvas_is_160": True,
            "margin_is_125_on_every_row": True,
            "margin_actually_enlarged_the_source_crop": True,
            "margin_actually_shrank_the_building_in_canvas": True,
            "zero_augmentation": True,
            "rejected_processing_absent": True,
            "zero_group_leakage": True,
            "zero_final_event_references": True,
            "differs_from_control_so_the_change_is_real": True,
        },
        "next_gate": "RUN_THE_LOADER_STAGE",
    }


def build_training_config(config: dict[str, Any], seed: int, epochs: int) -> dict[str, Any]:
    """Build exactly the configuration the trainer would consume."""

    baseline = yolo_baseline.load_config(project_path(config["baseline_config"]))
    run = json.loads(json.dumps(baseline))
    run.pop("completion", None)
    run.update(
        {
            "experiment_id": CANDIDATE_ID,
            "phase": 11,
            "status": "IN_PROGRESS",
            "dataset_id": config["variant"]["dataset_id"],
            "dataset_summary": config["dataset"]["dataset_summary"],
            "materialized_manifest": config["dataset"]["materialized_manifest"],
            "dataset_yaml": config["dataset"]["dataset_yaml"],
            "expected_dataset_sha256": config["dataset"]["expected_dataset_sha256"],
            "expected_effective_assignment_sha256": config["dataset"][
                "expected_effective_assignment_sha256"
            ],
            "expected_materialized_manifest_sha256": config["dataset"][
                "expected_materialized_manifest_sha256"
            ],
            "expected_counts": {
                "train": config["dataset"]["expected_counts"]["train"],
                "validation": config["dataset"]["expected_counts"]["validation"],
                "total": config["dataset"]["expected_counts"]["total"],
                "sources": config["dataset"]["expected_counts"]["sources"],
                "validation_source_class_cells": config["dataset"]["expected_counts"][
                    "validation_source_class_cells"
                ],
            },
        }
    )
    run["training"]["imgsz"] = 160
    run["training"]["seed"] = seed
    run["training"]["epochs"] = epochs
    return run


def validate_training_config(config: dict[str, Any], run: dict[str, Any], seed: int, epochs: int) -> None:
    baseline = yolo_baseline.load_config(project_path(config["baseline_config"]))
    for key in ("weights", "environment", "evaluation", "final_event_seal", "protocol_id"):
        require(run[key] == baseline[key], f"Control changed: {key}")
    require(run["training"]["imgsz"] == 160, "Combo input size is not 160")
    require(run["training"]["batch"] == 16, "Batch changed")
    require(run["training"]["workers"] == 0, "Worker policy changed")
    require(run["training"]["amp"] is False, "AMP changed")
    require(run["training"]["deterministic"] is True, "Determinism changed")
    require(run["training"]["patience"] == 0, "Early stopping entered the combo")
    require(run["training"]["save_period"] == 1, "Checkpoint policy changed")
    require(run["training"]["seed"] == seed, "Seed changed")
    require(run["training"]["epochs"] == epochs, "Epoch count changed")
    require(
        all(float(value) == 0.0 for value in run["training"]["augmentation"].values()),
        "Unregistered augmentation entered the combo",
    )
    require(
        yolo_baseline.augmentation_profile(run) is None,
        "The combo is a dataset-level candidate and must bind no phase-11 transform",
    )
    require(
        yolo_baseline.training_uses_zero_augmentation(run),
        "The combo run does not resolve to zero augmentation",
    )


def loader_audit(config: dict[str, Any], static_report_sha256: str) -> dict[str, Any]:
    run = build_training_config(config, seed=17, epochs=1)
    validate_training_config(config, run, seed=17, epochs=1)
    rows, input_audit = yolo_baseline.validate_inputs(run)
    environment = yolo_baseline.environment_record(run)
    yolo_baseline.validate_environment(run, environment)

    require(len(rows) == 3242, "The combo loader did not select the full population")
    require(
        input_audit["counts"] == {"TRAIN": 2270, "VALIDATION": 972},
        "The combo loader changed the split",
    )
    require(input_audit["zero_augmentation"], "Augmentation entered the combo loader")
    require(
        input_audit["final_event_audit"]["sealed_references"] == 0,
        "Final event entered the combo loader",
    )
    require(
        input_audit["source_data_reads_from_final_event"] == 0,
        "Final-event source was read",
    )
    require(
        input_audit["materialized_manifest_sha256"]
        == config["dataset"]["expected_materialized_manifest_sha256"],
        "The loader resolved a different manifest than the audited one",
    )

    return {
        "status": "PASS",
        "candidate_id": CANDIDATE_ID,
        "stage": "loader",
        "static_audit_sha256": static_report_sha256,
        "epochs_started": 0,
        "model_weights_loaded": False,
        "resolved_input_size": run["training"]["imgsz"],
        "resolved_dataset_yaml": run["dataset_yaml"],
        "resolved_manifest_sha256": input_audit["materialized_manifest_sha256"],
        "phase11_transform_bound": False,
        "zero_augmentation": True,
        "counts": input_audit["counts"],
        "total": input_audit["total"],
        "laura_references": input_audit["final_event_audit"]["sealed_references"],
        "laura_source_reads": input_audit["source_data_reads_from_final_event"],
        "checks": {
            "loader_uses_the_audited_dataset": True,
            "loader_uses_160_input": True,
            "loader_binds_no_phase11_transform": True,
            "loader_zero_augmentation": True,
            "loader_same_population_and_split": True,
            "loader_zero_final_event": True,
        },
        "next_gate": "REQUEST_SEPARATE_AUTHORIZATION_FOR_THE_SINGLE_TIMING_EPOCH",
    }


def register_static(config_path: Path, config: dict[str, Any], report_path: Path) -> None:
    config["no_training_result"]["status"] = "STATIC_PASS_NEEDS_LOADER"
    config["no_training_result"]["report_sha256"] = sha256_file(report_path)
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def register_loader(config_path: Path, config: dict[str, Any], report_path: Path) -> None:
    config["no_training_result"]["status"] = "PASS_NO_TRAINING_GATES_NEEDS_TIMING_EPOCH_AUTHORIZATION"
    config["no_training_result"]["loader_report_sha256"] = sha256_file(report_path)
    config["status"] = "NO_TRAINING_AUDIT_PASSED_TIMING_EPOCH_AUTHORIZED_NOT_STARTED"
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--stage", choices=("static", "loader"), required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_candidate(args.config)
    if args.stage == "static":
        report = static_audit(config)
        path = project_path(config["audit"]["sanitized_report"])
        yolo_baseline.write_json(path, report)
        register_static(args.config, config, path)
        logger.info(json.dumps(report, indent=2, sort_keys=True))
        return

    require(
        config["no_training_result"]["status"] == "STATIC_PASS_NEEDS_LOADER",
        "Run the static stage first",
    )
    static_path = project_path(config["audit"]["sanitized_report"])
    require(static_path.is_file(), "The static audit report is missing")
    require(
        sha256_file(static_path) == config["no_training_result"]["report_sha256"],
        "The static audit report changed after it was registered",
    )
    report = loader_audit(config, sha256_file(static_path))
    path = project_path(config["audit"]["sanitized_loader_report"])
    yolo_baseline.write_json(path, report)
    register_loader(args.config, config, path)
    logger.info(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
