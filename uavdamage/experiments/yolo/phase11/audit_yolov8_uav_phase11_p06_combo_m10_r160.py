#!/usr/bin/env python3
"""No-training safety audit for Y8-UAV-COMBO-M10-R160."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from uavdamage._logging import get_logger
from uavdamage._paths import ROOT
from uavdamage.experiments.yolo import run_yolov8_uav_phase9_baseline as yolo_baseline
from uavdamage.validity.validate_yolov8_uav_final_event_seal import audit_manifest, load_seal

logger = get_logger(__name__)

shared = yolo_baseline  # Historical module alias.


DEFAULT_CONFIG = ROOT / "configs/yolov8_uav_phase11_p06_combo_m10_r160.json"
CANDIDATE_ID = "Y8-UAV-COMBO-M10-R160"
CONTROL_SUMMARY = ROOT / "outputs/local_context/yolov8_uav_phase10/resolution_160/summary.json"
CONTROL_MANIFEST = (
    ROOT / "outputs/local_context/yolov8_uav_phase10/resolution_160/materialized_manifest.csv"
)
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
    require(config["candidate_id"] == CANDIDATE_ID, "This audit only serves M10-R160")
    require(config["phase"] == 11, "Unexpected phase")
    require(config["control"] == "Y8-UAV-R160", "The control must remain R160")
    require(config["dataset"]["materialized"] is True, "Materialize the dataset first")
    require(config["dataset"]["expected_dataset_sha256"], "Dataset fingerprint missing")
    require(
        config["dataset"]["expected_evaluation_target_sha256"],
        "Pre-materialized evaluation targets are missing",
    )
    require(config["candidate_metrics_may_be_viewed"] is False, "Metrics entered the audit")
    return config


def evaluation_target_audit(config: dict[str, Any]) -> dict[str, Any]:
    root = project_path(config["dataset"]["evaluation_target_root"])
    path = root / "summary.json"
    require(path.is_file(), "Evaluation target summary is missing")
    payload = json.loads(path.read_text(encoding="utf-8"))
    require(payload["status"] == "PASS", "Evaluation target summary is not PASS")
    require(
        payload["pillow"] == config["dataset"]["evaluation_target_pillow"],
        "Evaluation target Pillow version changed",
    )
    require(payload["input_size"] == 160, "Evaluation targets are not 160x160")
    require(
        payload["mask_count"] == config["dataset"]["expected_counts"]["validation"],
        "Evaluation target count changed",
    )
    require(payload["exact_manifest_pixel_counts"] is True, "Target pixel counts changed")
    require(
        payload["combined_mask_sha256"]
        == config["dataset"]["expected_evaluation_target_sha256"],
        "Evaluation target fingerprint changed",
    )
    require(len(list(root.glob("*.png"))) == payload["mask_count"], "Target PNG count changed")
    return {
        "status": "PASS",
        "mask_count": payload["mask_count"],
        "pillow": payload["pillow"],
        "combined_mask_sha256": payload["combined_mask_sha256"],
        "exact_manifest_pixel_counts": True,
    }


def static_audit(config: dict[str, Any]) -> dict[str, Any]:
    summary_path = project_path(config["dataset"]["dataset_summary"])
    manifest_path = project_path(config["dataset"]["materialized_manifest"])
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    require(summary["status"] == "PASS", "Dataset summary is not PASS")
    require(summary["candidate_id"] == CANDIDATE_ID, "Dataset candidate ID changed")
    require(summary["variant_name"] == "combo_m10_r160", "Dataset variant changed")
    require(all(summary["checks"].values()), "A dataset check no longer passes")
    require(
        summary["core_dataset_fingerprint_sha256"]
        == config["dataset"]["expected_dataset_sha256"],
        "Dataset fingerprint changed after registration",
    )
    require(
        sha256_file(manifest_path)
        == config["dataset"]["expected_materialized_manifest_sha256"],
        "Materialized manifest changed after registration",
    )

    baseline = json.loads(BASELINE_SUMMARY.read_text(encoding="utf-8"))
    control = json.loads(CONTROL_SUMMARY.read_text(encoding="utf-8"))
    require(
        summary["effective_assignment_fingerprint_sha256"]
        == baseline["effective_assignment_fingerprint_sha256"]
        == control["effective_assignment_fingerprint_sha256"],
        "Frozen train/validation assignment changed",
    )
    require(
        summary["core_dataset_fingerprint_sha256"] != control["core_dataset_fingerprint_sha256"],
        "Candidate is byte-identical to R160; margin was not applied",
    )

    rows = yolo_baseline.read_csv(manifest_path)
    control_rows = yolo_baseline.read_csv(CONTROL_MANIFEST)
    control_by_id = {row["sample_id"]: row for row in control_rows}
    expected = config["dataset"]["expected_counts"]
    counts = Counter(row["future_split"] for row in rows)
    require(len(rows) == expected["total"], "Unexpected row count")
    require(
        counts == {"TRAIN": expected["train"], "VALIDATION": expected["validation"]},
        "Unexpected split counts",
    )
    require(len({row["source_file"] for row in rows}) == expected["sources"], "Source count changed")
    require(set(control_by_id) == {row["sample_id"] for row in rows}, "Identities changed")

    for row in rows:
        control_row = control_by_id[row["sample_id"]]
        require(row["future_split"] == control_row["future_split"], "A split role changed")
        require(row["class_id"] == control_row["class_id"], "A class label changed")
        require(row["augmentation_applied"] == "False", "Augmentation entered the dataset")
        require(row["dark_rgb_validity_used"] == "False", "Dark-RGB validity reappeared")
        require(row["global_auto_contrast_applied"] == "False", "Auto-contrast reappeared")
        require(row["median_3x3_applied"] == "False", "Median denoising reappeared")
        require(int(row["width"]) == 160 and int(row["height"]) == 160, "Canvas is not 160")
        require(float(row["context_margin_fraction"]) == 0.1, "Margin is not 10 percent")

    larger_crops = sum(
        int(row["source_crop_width"]) > int(control_by_id[row["sample_id"]]["source_crop_width"])
        or int(row["source_crop_height"])
        > int(control_by_id[row["sample_id"]]["source_crop_height"])
        for row in rows
    )
    smaller_polygon = sum(
        float(row["polygon_area_fraction"])
        < float(control_by_id[row["sample_id"]]["polygon_area_fraction"])
        for row in rows
    )
    require(larger_crops >= int(0.95 * len(rows)), "Margin did not enlarge almost every crop")
    require(
        smaller_polygon >= int(0.95 * len(rows)),
        "Margin did not shrink the building inside almost every canvas",
    )

    for field in ("sample_id", "building_group_id", "split_group_id"):
        train = {row[field] for row in rows if row["future_split"] == "TRAIN"}
        validation = {row[field] for row in rows if row["future_split"] == "VALIDATION"}
        require(not train & validation, f"Train/validation leakage in {field}")

    seal, rules = load_seal(project_path("configs/yolov8_uav_final_event_seal.json"))
    final_event = audit_manifest(manifest_path, rules)
    require(final_event["sealed_references"] == 0, "Final event entered the dataset")
    target_audit = evaluation_target_audit(config)
    return {
        "status": "PASS_NO_TRAINING_GATES_NEEDS_LOADER",
        "candidate_id": CANDIDATE_ID,
        "control": "Y8-UAV-R160",
        "stage": "static",
        "epochs_started": 0,
        "model_weights_loaded": False,
        "context_margin_fraction": 0.1,
        "input_size": 160,
        "total_rows": len(rows),
        "counts": dict(counts),
        "rows_with_larger_source_crop_than_control": larger_crops,
        "rows_with_smaller_polygon_canvas_fraction_than_control": smaller_polygon,
        "evaluation_targets": target_audit,
        "final_event_seal_id": seal["seal_id"],
        "laura_references": 0,
        "dataset_fingerprint_sha256": summary["core_dataset_fingerprint_sha256"],
        "materialized_manifest_sha256": summary["materialized_manifest_sha256"],
        "checks": {
            "same_3242_identities_as_control": True,
            "same_train_validation_roles_as_control": True,
            "same_class_labels_as_control": True,
            "canvas_is_160": True,
            "margin_is_10_on_every_row": True,
            "margin_actually_enlarged_the_source_crop": True,
            "margin_actually_shrank_the_building_in_canvas": True,
            "evaluation_targets_frozen": True,
            "zero_augmentation": True,
            "rejected_processing_absent": True,
            "zero_group_leakage": True,
            "zero_final_event_references": True,
            "differs_from_control_so_the_change_is_real": True,
        },
        "next_gate": "RUN_THE_LOADER_STAGE",
    }


def portable_dataset_yaml(config: dict[str, Any]) -> Path:
    """Write the absolute dataset root for whichever Mac opens the package."""

    original = project_path(config["dataset"]["dataset_yaml"])
    payload = yaml.safe_load(original.read_text(encoding="utf-8"))
    payload["path"] = str(original.parent.resolve())
    runtime = original.with_name("dataset.runtime.yaml")
    runtime.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return runtime


def build_training_config(config: dict[str, Any], seed: int, epochs: int) -> dict[str, Any]:
    baseline = yolo_baseline.load_config(project_path(config["baseline_config"]))
    run = json.loads(json.dumps(baseline))
    run.pop("completion", None)
    runtime_yaml = portable_dataset_yaml(config)
    run.update(
        {
            "experiment_id": CANDIDATE_ID,
            "phase": 11,
            "status": "IN_PROGRESS",
            "dataset_id": config["variant"]["dataset_id"],
            "dataset_summary": config["dataset"]["dataset_summary"],
            "materialized_manifest": config["dataset"]["materialized_manifest"],
            "dataset_yaml": runtime_yaml.relative_to(ROOT).as_posix(),
            "expected_dataset_sha256": config["dataset"]["expected_dataset_sha256"],
            "expected_effective_assignment_sha256": config["dataset"][
                "expected_effective_assignment_sha256"
            ],
            "expected_materialized_manifest_sha256": config["dataset"][
                "expected_materialized_manifest_sha256"
            ],
            "expected_counts": dict(config["dataset"]["expected_counts"]),
        }
    )
    run["training"]["imgsz"] = 160
    run["training"]["seed"] = seed
    run["training"]["epochs"] = epochs
    return run


def validate_training_config(config: dict[str, Any], run: dict[str, Any], seed: int, epochs: int) -> None:
    baseline = yolo_baseline.load_config(project_path(config["baseline_config"]))
    for key in ("weights", "environment", "evaluation", "final_event_seal", "protocol_id"):
        require(run[key] == baseline[key], f"Frozen setting changed: {key}")
    require(run["training"]["imgsz"] == 160, "Input size changed")
    require(run["training"]["batch"] == 16, "Batch changed")
    require(run["training"]["workers"] == 0, "Worker policy changed")
    require(run["training"]["amp"] is False, "AMP changed")
    require(run["training"]["deterministic"] is True, "Determinism changed")
    require(run["training"]["patience"] == 0, "Early stopping entered the run")
    require(run["training"]["save_period"] == 1, "Checkpoint policy changed")
    require(run["training"]["seed"] == seed, "Seed changed")
    require(run["training"]["epochs"] == epochs, "Epoch count changed")
    require(
        all(float(value) == 0.0 for value in run["training"]["augmentation"].values()),
        "Augmentation entered the run",
    )
    require(yolo_baseline.augmentation_profile(run) is None, "A phase-11 transform was bound")
    require(yolo_baseline.training_uses_zero_augmentation(run), "Zero augmentation did not resolve")


def loader_audit(config: dict[str, Any], static_report_sha256: str) -> dict[str, Any]:
    run = build_training_config(config, seed=17, epochs=1)
    validate_training_config(config, run, seed=17, epochs=1)
    rows, input_audit = yolo_baseline.validate_inputs(run)
    environment = yolo_baseline.environment_record(run)
    yolo_baseline.validate_environment(run, environment)
    require(len(rows) == 3242, "Loader did not select the full population")
    require(input_audit["counts"] == {"TRAIN": 2270, "VALIDATION": 972}, "Split changed")
    require(input_audit["zero_augmentation"], "Augmentation entered the loader")
    require(input_audit["final_event_audit"]["sealed_references"] == 0, "Final event entered")
    require(input_audit["source_data_reads_from_final_event"] == 0, "Final event was read")
    return {
        "status": "PASS",
        "candidate_id": CANDIDATE_ID,
        "stage": "loader",
        "static_audit_sha256": static_report_sha256,
        "epochs_started": 0,
        "model_weights_loaded": False,
        "resolved_input_size": 160,
        "resolved_dataset_yaml": run["dataset_yaml"],
        "resolved_manifest_sha256": input_audit["materialized_manifest_sha256"],
        "phase11_transform_bound": False,
        "zero_augmentation": True,
        "counts": input_audit["counts"],
        "total": input_audit["total"],
        "laura_references": 0,
        "laura_source_reads": 0,
        "checks": {
            "loader_uses_the_audited_dataset": True,
            "loader_uses_160_input": True,
            "loader_binds_no_phase11_transform": True,
            "loader_zero_augmentation": True,
            "loader_same_population_and_split": True,
            "loader_zero_final_event": True,
        },
        "next_gate": "RUN_THE_SINGLE_AUTHORIZED_TIMING_EPOCH",
    }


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
        config["no_training_result"]["status"] = "STATIC_PASS_NEEDS_LOADER"
        config["no_training_result"]["report_sha256"] = sha256_file(path)
        args.config.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        logger.info(json.dumps(report, indent=2, sort_keys=True))
        return

    require(config["no_training_result"]["status"] == "STATIC_PASS_NEEDS_LOADER", "Run static first")
    static_path = project_path(config["audit"]["sanitized_report"])
    require(sha256_file(static_path) == config["no_training_result"]["report_sha256"], "Static audit changed")
    report = loader_audit(config, sha256_file(static_path))
    path = project_path(config["audit"]["sanitized_loader_report"])
    yolo_baseline.write_json(path, report)
    config["no_training_result"]["status"] = "PASS_NO_TRAINING_GATES_NEEDS_TIMING_EPOCH_AUTHORIZATION"
    config["no_training_result"]["loader_report_sha256"] = sha256_file(path)
    config["status"] = "NO_TRAINING_AUDIT_PASSED_TIMING_EPOCH_AUTHORIZED_NOT_STARTED"
    args.config.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    logger.info(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
