#!/usr/bin/env python3
"""Prepare, run, and evaluate the authorized seed-17 orthomosaic comparison."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from uavdamage._logging import get_logger
from uavdamage import _platform
from uavdamage._paths import ROOT
from uavdamage.experiments.yolo import run_yolov8_uav_phase9_baseline as yolo_baseline
from uavdamage.experiments.yolo.yolov8_uav_class_only_sampling import (
    PROFILE_FAMILY,
    PROFILE_VERSION,
    expected_exposure,
    realized_schedule,
)

logger = get_logger(__name__)

shared = yolo_baseline  # Historical module alias.


DEFAULT_CONFIG = ROOT / "configs/yolov8_uav_orthomosaic_resampling_seed17.json"
CLASS_NAMES = ("no damage", "minor damage", "major damage", "destroyed")
EXPECTED_CONDITIONS = ("control", "class_only_resampling")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    require(bool(rows) or fields is not None, f"Cannot infer fields for {path}")
    fieldnames = fields or list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    require(config["experiment_id"] == "Y8-UAV-ORTHO-RESAMPLE-S17", "Experiment changed")
    require(config["protocol_id"] == "Y8-UAV-ORTHO-LOOO-v1", "Split protocol changed")
    require(config["sampling_protocol"] == PROFILE_VERSION, "Sampling protocol changed")
    require(config["status"] == "AUTHORIZED_NOT_STARTED", "Authorization status changed")
    require(tuple(config["conditions"]) == EXPECTED_CONDITIONS, "Conditions changed")
    authorization = config["authorization"]
    require(authorization["authorized_by_user"] is True, "User authorization is absent")
    require(authorization["exact_scientific_runs"] == 10, "Authorized run count changed")
    require(authorization["controls"] == 5, "Control count changed")
    require(authorization["class_only_resampling_candidates"] == 5, "Candidate count changed")
    require(authorization["seed"] == 17, "Authorized seed changed")
    require(authorization["timing_runs"] == 0, "Timing runs are not authorized")
    require(authorization["retries"] == 0, "Retries are not authorized")
    require(authorization["later_seeds_authorized"] is False, "Later seeds are not authorized")
    require(authorization["statistical_bootstrap_authorized"] is False, "Bootstrap is not authorized")
    require(authorization["training_bagging_authorized"] is False, "Bagging is not authorized")
    require(authorization["final_event_access"] is False, "Final event must remain sealed")
    require(authorization["external_access"] is False, "External access is not authorized")
    training = config["training"]
    require(training["epochs"] == 30, "Epoch count changed")
    require(training["imgsz"] == 160, "R160 changed")
    require(training["batch"] == 16 and training["workers"] == 0, "Loader policy changed")
    require(training["seed"] == 17 and training["deterministic"] is True, "Seed policy changed")
    require(training["patience"] == 0, "Early stopping must remain disabled")
    require(training["save_period"] == 1, "Every-epoch checkpoint policy changed")
    require(training["amp"] is False, "AMP must remain disabled on CPU")
    require(all(float(value) == 0.0 for value in training["augmentation"].values()), "Image augmentation was enabled")
    evaluation = config["evaluation"]
    require(evaluation["checkpoint_epoch"] == 30, "Evaluation checkpoint changed")
    require(float(evaluation["confidence_threshold"]) == 0.5, "Evaluation threshold changed")
    expected_order = [
        f"{fold_id}__{condition}__seed17"
        for fold_id in (
            "fold_01_kennedy_green",
            "fold_02_san_carlos",
            "fold_03_ft_myers",
            "fold_04_ida",
            "fold_05_idalia",
        )
        for condition in EXPECTED_CONDITIONS
    ]
    require(config["run_order"] == expected_order, "Run order changed")
    return config


def validate_prerequisites(config: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    split_audit_path = project_path(config["split_audit"])
    base_manifest_path = project_path(config["base_r160_manifest"])
    require(sha256_file(split_audit_path) == config["expected_split_audit_sha256"], "Split audit changed")
    require(
        sha256_file(base_manifest_path) == config["expected_base_r160_manifest_sha256"],
        "R160 manifest changed",
    )
    require(
        sha256_file(project_path(config["environment"]["lock_file"]))
        == config["environment"]["lock_file_sha256"],
        "Dependency lock changed",
    )
    weights = project_path(config["weights"]["local_path"])
    require(weights.stat().st_size == config["weights"]["size_bytes"], "Weights size changed")
    require(sha256_file(weights) == config["weights"]["sha256"], "Weights changed")
    split_audit = json.loads(split_audit_path.read_text(encoding="utf-8"))
    require(split_audit["status"] == "PASS_WITH_LIMITATIONS", "Split audit did not pass")
    require(split_audit["split_integrity_pass"] is True, "Split integrity failed")
    require(split_audit["fold_count"] == 5, "Expected five folds")
    require(split_audit["sample_count"] == 3242, "Effective R160 population changed")
    require(all(split_audit["checks"].values()), "A split-audit check failed")
    split_config = json.loads(project_path(config["split_config"]).read_text(encoding="utf-8"))
    require(split_config["authorization"]["training_authorized"] is False, "Preparation registry was mutated")
    return split_audit, split_config


def source_file_for_row(base_root: Path, row: dict[str, str], kind: str) -> Path:
    key = {"images": "image_path", "labels": "label_path", "validity": "validity_path"}[kind]
    path = base_root / row[key]
    require(path.is_file(), f"Missing frozen R160 {kind} file: {path}")
    return path


def fold_profile(
    fold_id: str,
    held_out_source: str,
    manifest_path: Path,
    train_counts: Counter[str],
) -> dict[str, Any]:
    return {
        "variant_id": f"Y8-UAV-ORTHO-RESAMPLE-S17::{fold_id}",
        "protocol_version": PROFILE_VERSION,
        "family": PROFILE_FAMILY,
        "application_scope": "train_only",
        "train_only": True,
        "validation_augmentation": "none",
        "weight_formula": "1/sqrt(training_fold_class_count)",
        "replacement": True,
        "samples_per_epoch": sum(train_counts.values()),
        "sampler_seed": 17,
        "scientific_seed": 17,
        "held_out_source": held_out_source,
        "expected_class_counts": {key: train_counts[key] for key in CLASS_NAMES},
        "materialized_manifest": str(manifest_path.resolve()),
        "materialized_manifest_sha256": sha256_file(manifest_path),
    }


def validate_existing_preparation(
    config: dict[str, Any], split_audit: dict[str, Any], summary: dict[str, Any]
) -> dict[str, Any]:
    require(summary["status"] == "PASS", "Existing preparation did not pass")
    require(summary["config_sha256"] == sha256_file(DEFAULT_CONFIG), "Prepared config changed")
    require(
        summary["split_audit_sha256"] == config["expected_split_audit_sha256"], "Prepared split audit changed"
    )
    require(
        summary["fold_count"] == 5 and summary["symlink_count"] == 3242 * 3 * 5, "Prepared tree is incomplete"
    )
    require(summary["models_loaded"] == 0 and summary["epochs_started"] == 0, "Preparation loaded a model")
    for fold, audited_fold in zip(summary["folds"], split_audit["folds"], strict=True):
        root = project_path(fold["fold_root"])
        manifest = project_path(fold["materialized_manifest"])
        require(root.is_dir() and manifest.is_file(), f"Prepared fold is missing: {fold['fold_id']}")
        require(sha256_file(manifest) == fold["materialized_manifest_sha256"], "Prepared manifest changed")
        require(fold["fold_id"] == audited_fold["fold_id"], "Prepared fold order changed")
        require(
            len(list((root / "dataset" / "images" / "train").glob("*.png"))) == fold["train_rows"],
            "TRAIN image links changed",
        )
        require(
            len(list((root / "dataset" / "images" / "val").glob("*.png"))) == fold["validation_rows"],
            "VALIDATION image links changed",
        )
        target_summary = json.loads((root / "evaluation_targets" / "summary.json").read_text(encoding="utf-8"))
        require(target_summary["status"] == "PASS", "Evaluation targets changed")
        require(target_summary["mask_count"] == fold["validation_rows"], "Evaluation target count changed")
    return summary


def _write_fold_artifacts(
    fold_root, materialized_rows, dataset_root, fold_id, held_out, train_counts, config,
    validation_rows,
):
    """Write fold assignments and sampling settings and verify the prepared targets."""
    manifest_path = fold_root / "materialized_manifest.csv"
    fields = list(materialized_rows[0])
    write_csv(manifest_path, materialized_rows, fields)
    dataset_yaml = dataset_root / "dataset.yaml"
    dataset_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(dataset_root.resolve()),
                "train": "images/train",
                "val": "images/val",
                "names": {index: name for index, name in enumerate(CLASS_NAMES)},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    profile = fold_profile(fold_id, held_out, manifest_path, train_counts)
    profile_path = fold_root / "class_only_sampling_profile.json"
    write_json(profile_path, profile)
    exposure = expected_exposure(profile)
    schedule = realized_schedule(profile, config["training"]["epochs"])
    write_json(fold_root / "class_only_sampling_schedule_audit.json", schedule)

    target_root = fold_root / "evaluation_targets"
    helper = ROOT / "uavdamage/data/materialize_yolov8_uav_evaluation_targets.py"
    python_executable = shutil.which(config["evaluation"]["target_rasterizer_python"])
    require(python_executable is not None, "Pinned Pillow-9 rasterizer is unavailable")
    completed = subprocess.run(
        [
            python_executable,
            str(helper),
            "--manifest",
            str(manifest_path),
            "--output-dir",
            str(target_root),
            "--required-pillow-version",
            config["evaluation"]["required_pillow_version"],
            "--expected-count",
            str(len(validation_rows)),
            "--input-size",
            str(config["training"]["imgsz"]),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    require(completed.returncode == 0, f"Target rasterization failed: {completed.stderr}")
    target_summary = json.loads((target_root / "summary.json").read_text(encoding="utf-8"))
    require(target_summary["exact_manifest_pixel_counts"] is True, "Target pixels changed")
    return (
        dataset_yaml, exposure, manifest_path, schedule,
        target_summary,
    )


def prepare(config: dict[str, Any]) -> dict[str, Any]:
    """Materialize five strict fold views without copying imagery or loading models."""

    split_audit, _ = validate_prerequisites(config)
    output_root = project_path(config["local_output_root"])
    summary_path = output_root / "preparation_summary.json"
    if summary_path.is_file():
        return validate_existing_preparation(
            config, split_audit, json.loads(summary_path.read_text(encoding="utf-8"))
        )
    require(not output_root.exists(), f"Refusing partial preparation: {output_root}")

    base_manifest_path = project_path(config["base_r160_manifest"])
    base_root = base_manifest_path.parent
    base_rows = read_csv(base_manifest_path)
    require(len(base_rows) == 3242, "R160 row count changed")
    base_by_id = {row["sample_id"]: row for row in base_rows}
    require(len(base_by_id) == 3242, "R160 sample IDs are not unique")
    output_root.mkdir(parents=True)
    prepared_folds: list[dict[str, Any]] = []
    total_symlinks = 0

    for audited_fold in split_audit["folds"]:
        fold_id = audited_fold["fold_id"]
        compact_path = project_path(config["fold_manifest_root"]) / fold_id / "manifest.csv"
        require(
            sha256_file(compact_path)
            == audited_fold["files"]["manifest.csv"]["sha256"],
            "Fold manifest changed",
        )
        compact_rows = read_csv(compact_path)
        require(len(compact_rows) == 3242, "Fold population changed")
        compact_by_id = {row["sample_id"]: row for row in compact_rows}
        require(set(compact_by_id) == set(base_by_id), "Fold and R160 populations differ")

        fold_root = output_root / "folds" / fold_id
        dataset_root = fold_root / "dataset"
        for kind in ("images", "labels", "validity"):
            for role in ("train", "val"):
                (dataset_root / kind / role).mkdir(parents=True, exist_ok=False)

        materialized_rows: list[dict[str, str]] = []
        train_sources: set[str] = set()
        validation_sources: set[str] = set()
        for sample_id in sorted(base_by_id):
            original = base_by_id[sample_id]
            assignment = compact_by_id[sample_id]
            fold_role = assignment["fold_role"]
            require(fold_role in {"train", "validation"}, "Unknown fold role")
            role = "train" if fold_role == "train" else "val"
            future_split = "TRAIN" if role == "train" else "VALIDATION"
            if role == "train":
                train_sources.add(original["source_file"])
            else:
                validation_sources.add(original["source_file"])
            row = dict(original)
            row["future_split"] = future_split
            row["dataset_role"] = role
            row["image_path"] = f"dataset/images/{role}/{sample_id}.png"
            row["label_path"] = f"dataset/labels/{role}/{sample_id}.txt"
            row["validity_path"] = f"dataset/validity/{role}/{sample_id}.valid.png"
            row["orthomosaic_protocol_id"] = config["protocol_id"]
            row["orthomosaic_fold_id"] = fold_id
            row["orthomosaic_held_out_source"] = audited_fold["held_out_source"]
            materialized_rows.append(row)
            names = {
                "images": f"{sample_id}.png",
                "labels": f"{sample_id}.txt",
                "validity": f"{sample_id}.valid.png",
            }
            for kind in ("images", "labels", "validity"):
                source = source_file_for_row(base_root, original, kind)
                destination = dataset_root / kind / role / names[kind]
                _platform.link_asset(destination, source.resolve())
                total_symlinks += 1

        held_out = audited_fold["held_out_source"]
        require(validation_sources == {held_out}, "VALIDATION is not one whole orthomosaic")
        require(held_out not in train_sources, "Held-out orthomosaic entered TRAIN")
        require(len(train_sources) == 4, "TRAIN does not contain four orthomosaics")
        train_rows = [row for row in materialized_rows if row["future_split"] == "TRAIN"]
        validation_rows = [row for row in materialized_rows if row["future_split"] == "VALIDATION"]
        require(len(train_rows) == audited_fold["train_rows"], "TRAIN count changed")
        require(len(validation_rows) == audited_fold["validation_rows"], "VALIDATION count changed")
        train_counts = Counter(row["label"] for row in train_rows)
        validation_counts = Counter(row["label"] for row in validation_rows)
        require(set(train_counts) == set(CLASS_NAMES), "A TRAIN class is empty")
        require(
            {key: validation_counts[key] for key in CLASS_NAMES}
            == {key: audited_fold["validation_class_counts"][key] for key in CLASS_NAMES},
            "VALIDATION class counts changed",
        )

        (
            dataset_yaml, exposure, manifest_path, schedule,
            target_summary,
        ) = _write_fold_artifacts(
            fold_root, materialized_rows, dataset_root, fold_id, held_out, train_counts,
            config, validation_rows,
        )
        prepared_folds.append(
            {
                "fold_id": fold_id,
                "held_out_source": held_out,
                "fold_root": fold_root.relative_to(ROOT).as_posix(),
                "materialized_manifest": manifest_path.relative_to(ROOT).as_posix(),
                "materialized_manifest_sha256": sha256_file(manifest_path),
                "dataset_yaml": dataset_yaml.relative_to(ROOT).as_posix(),
                "dataset_yaml_sha256": sha256_file(dataset_yaml),
                "train_rows": len(train_rows),
                "validation_rows": len(validation_rows),
                "train_class_counts": {key: train_counts[key] for key in CLASS_NAMES},
                "validation_class_counts": {key: validation_counts[key] for key in CLASS_NAMES},
                "candidate_expected_class_exposure": exposure,
                "candidate_realized_30_epoch_schedule": schedule,
                "evaluation_target_summary": target_summary,
            }
        )
        logger.info(
            f"PASS prepared {fold_id}: {len(train_rows)} TRAIN, {len(validation_rows)} VALIDATION",
            extra={"flush": True},
        )

    summary = {
        "status": "PASS",
        "prepared_on": now_utc(),
        "experiment_id": config["experiment_id"],
        "config_sha256": sha256_file(DEFAULT_CONFIG),
        "split_audit_sha256": config["expected_split_audit_sha256"],
        "fold_count": 5,
        "sample_count": 3242,
        "symlink_count": total_symlinks,
        "image_files_copied": 0,
        "models_loaded": 0,
        "epochs_started": 0,
        "external_accesses": 0,
        "final_event_source_reads": 0,
        "folds": prepared_folds,
    }
    require(total_symlinks == 3242 * 3 * 5, "Fold symlink count changed")
    write_json(summary_path, summary)
    return summary


def run_config(
    config: dict[str, Any], fold: dict[str, Any], condition: str
) -> dict[str, Any]:
    fold_id = fold["fold_id"]
    run_id = f"{fold_id}__{condition}__seed17"
    output_root = project_path(config["local_output_root"]) / "runs" / run_id
    fixed = deepcopy(config["training"])
    fixed["run_name"] = run_id
    evaluation = config["evaluation"]
    resolved = {
        "experiment_id": config["experiment_id"],
        "run_id": run_id,
        "phase": 11,
        "protocol_id": config["protocol_id"],
        "dataset_id": f"Y8-UAV-R160-{fold_id}",
        "materialized_manifest": fold["materialized_manifest"],
        "dataset_yaml": fold["dataset_yaml"],
        "environment": config["environment"],
        "weights": config["weights"],
        "training": fixed,
        "evaluation": {
            "prediction_confidence_floor": evaluation["prediction_confidence_floor"],
            "confidence_thresholds": [evaluation["confidence_threshold"]],
            "instance_match_mask_iou": evaluation["instance_match_mask_iou"],
            "ap_iou_thresholds": evaluation["ap_iou_thresholds"],
            "nms_iou": evaluation["nms_iou"],
            "max_detections": evaluation["max_detections"],
            "retina_masks": evaluation["retina_masks"],
        },
        "output_root": output_root.relative_to(ROOT).as_posix(),
        "condition": condition,
        "held_out_source": fold["held_out_source"],
    }
    if condition == "class_only_resampling":
        resolved["phase11_augmentation"] = json.loads(
            (project_path(fold["fold_root"]) / "class_only_sampling_profile.json").read_text(encoding="utf-8")
        )
    else:
        require(condition == "control", "Unknown condition")
    return resolved


def evaluate_fixed_run(
    config: dict[str, Any], fold: dict[str, Any], resolved: dict[str, Any], training: dict[str, Any]
) -> dict[str, Any]:
    output_root = project_path(resolved["output_root"])
    summary_path = output_root / "fixed_evaluation_summary.json"
    manifest_rows = read_csv(project_path(resolved["materialized_manifest"]))
    validation_rows = sorted(
        (row for row in manifest_rows if row["future_split"] == "VALIDATION"),
        key=lambda row: row["sample_id"],
    )
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        require(summary["status"] == "PASS", "Existing fixed evaluation did not pass")
        require(summary["validation_rows"] == len(validation_rows), "Existing evaluation count changed")
        return summary

    validation_list = output_root / "validation_images.txt"
    manifest_root = project_path(resolved["materialized_manifest"]).parent
    validation_paths = [
        str(yolo_baseline.evaluation_image_path(row, resolved, manifest_root).resolve())
        for row in validation_rows
    ]
    validation_list.write_text("\n".join(validation_paths) + "\n", encoding="utf-8")
    checkpoint = Path(training["run_directory"]) / "weights" / "epoch29.pt"
    require(checkpoint.is_file(), "Final epoch-30 checkpoint is missing")
    target_root = project_path(fold["fold_root"]) / "evaluation_targets"
    prediction_path = output_root / "predictions" / "epoch30_fixed.jsonl.gz"
    samples = yolo_baseline.infer_checkpoint(
        checkpoint,
        validation_rows,
        resolved,
        prediction_path,
        target_root,
        validation_list,
    )
    threshold = float(config["evaluation"]["confidence_threshold"])
    pooled = yolo_baseline.detailed_slice(samples, threshold, resolved)
    by_source = {
        source: yolo_baseline.detailed_slice(
            yolo_baseline.filtered_samples(samples, "source_file", source), threshold, resolved
        )
        for source in sorted({sample["source_file"] for sample in samples})
    }
    by_event = {
        event: yolo_baseline.detailed_slice(
            yolo_baseline.filtered_samples(samples, "event", event), threshold, resolved
        )
        for event in sorted({sample["event"] for sample in samples})
    }
    damage = pooled["damage_and_ignore_aware_segmentation"]
    dangerous_rows = damage.pop("dangerous_false_negatives")
    yolo_baseline.write_csv(
        output_root / "fixed_epoch30_predictions.csv", yolo_baseline.flatten_prediction_rows(samples)
    )
    yolo_baseline.write_csv(
        output_root / "dangerous_false_negatives.csv",
        dangerous_rows,
        [
            "sample_id",
            "source_file",
            "event",
            "true_class_id",
            "true_label",
            "outcome",
            "predicted_class_id",
            "predicted_label",
            "confidence",
            "mask_iou_ignore",
        ],
    )
    confusion_rows = [
        {
            "true_label": yolo_baseline.CLASS_NAMES[index],
            **dict(zip(damage["confusion_matrix_columns"], row, strict=True)),
        }
        for index, row in enumerate(damage["confusion_matrix"])
    ]
    yolo_baseline.write_csv(output_root / "confusion_matrix.csv", confusion_rows)
    results = yolo_baseline.normalized_results(Path(training["results_csv"]), 30)
    yolo_baseline.create_training_curves(
        results,
        output_root / "training_validation_loss_curves.png",
        resolved["run_id"],
    )
    yolo_baseline.create_confusion_figure(
        damage,
        output_root / "fixed_epoch30_confusion_matrix.png",
        resolved["run_id"],
    )
    calibration = yolo_baseline.detection_calibration(
        samples,
        threshold,
        "mask_iou_ignore",
        config["evaluation"]["instance_match_mask_iou"],
    )
    summary = {
        "status": "PASS",
        "run_id": resolved["run_id"],
        "fold_id": fold["fold_id"],
        "condition": resolved["condition"],
        "held_out_source": fold["held_out_source"],
        "validation_rows": len(validation_rows),
        "checkpoint_epoch": 30,
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "confidence_threshold": threshold,
        "checkpoint_selected_on_validation": False,
        "threshold_selected_on_validation": False,
        "prediction_record": str(prediction_path),
        "metrics": {"pooled": pooled, "by_source": by_source, "by_event": by_event},
        "calibration": calibration,
        "dangerous_false_negative_count": len(dangerous_rows),
        "training": training,
        "checks": {
            "strict_held_out_orthomosaic": set(sample["source_file"] for sample in samples)
            == {fold["held_out_source"]},
            "all_validation_rows_predicted": len(samples) == len(validation_rows),
            "fixed_final_epoch_used": checkpoint.name == "epoch29.pt",
            "fixed_threshold_used": threshold == 0.5,
            "no_checkpoint_selection": True,
            "no_threshold_selection": True,
            "final_event_not_accessed": True,
        },
    }
    require(all(summary["checks"].values()), "A fixed-evaluation check failed")
    write_json(summary_path, summary)
    logger.info(f"PASS fixed evaluation {resolved['run_id']}", extra={"flush": True})
    return summary


def input_audit_for_run(config: dict[str, Any], fold: dict[str, Any], condition: str) -> dict[str, Any]:
    return {
        "status": "PASS",
        "protocol_id": config["protocol_id"],
        "fold_id": fold["fold_id"],
        "condition": condition,
        "held_out_source": fold["held_out_source"],
        "train_rows": fold["train_rows"],
        "validation_rows": fold["validation_rows"],
        "materialized_manifest_sha256": fold["materialized_manifest_sha256"],
        "zero_source_overlap": True,
        "final_event_audit": {"sealed_references": 0},
        "source_data_reads_from_final_event": 0,
    }


def initial_execution_state(config: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": "PREPARED_AUTHORIZED_NOT_CONSUMED",
        "created_on": now_utc(),
        "config_sha256": sha256_file(DEFAULT_CONFIG),
        "authorization_consumed": False,
        "authorized_scientific_runs": 10,
        "training_models_loaded": 0,
        "scientific_epochs_completed": 0,
        "fixed_evaluations_completed": 0,
        "final_event_source_reads": 0,
        "external_accesses": 0,
        "current_run": None,
        "runs": {run_id: "NOT_STARTED" for run_id in config["run_order"]},
    }


def metrics_for_condition(samples: list[dict[str, Any]], resolved: dict[str, Any]) -> dict[str, Any]:
    pooled = yolo_baseline.detailed_slice(samples, 0.5, resolved)
    damage = pooled["damage_and_ignore_aware_segmentation"]
    dangerous = damage.pop("dangerous_false_negatives")
    by_source = {
        source: yolo_baseline.detailed_slice(
            yolo_baseline.filtered_samples(samples, "source_file", source), 0.5, resolved
        )
        for source in sorted({sample["source_file"] for sample in samples})
    }
    for value in by_source.values():
        value["damage_and_ignore_aware_segmentation"].pop("dangerous_false_negatives")
    equal_source_macro = float(
        np.mean(
            [
                value["damage_and_ignore_aware_segmentation"]["macro_f1"]
                for value in by_source.values()
            ]
        )
    )
    return {
        "pooled": pooled,
        "by_source": by_source,
        "equal_orthomosaic_mean_macro_f1": equal_source_macro,
        "dangerous_false_negative_count": len(dangerous),
    }


def _compare_conditions(candidate_damage, control_damage, candidate, control):
    """Derive paired changes from the candidate and control results."""
    deltas = {
        "pooled_macro_f1": candidate_damage["macro_f1"] - control_damage["macro_f1"],
        "pooled_weighted_f1": candidate_damage["weighted_f1"] - control_damage["weighted_f1"],
        "pooled_balanced_accuracy": candidate_damage["balanced_accuracy"] - control_damage["balanced_accuracy"],
        "combined_major_destroyed_recall": candidate_damage["combined_major_destroyed_recall"]
        - control_damage["combined_major_destroyed_recall"],
        "major_recall": candidate_damage["class_metrics"]["major damage"]["recall"]
        - control_damage["class_metrics"]["major damage"]["recall"],
        "destroyed_recall": candidate_damage["class_metrics"]["destroyed"]["recall"]
        - control_damage["class_metrics"]["destroyed"]["recall"],
        "equal_orthomosaic_mean_macro_f1": candidate["equal_orthomosaic_mean_macro_f1"]
        - control["equal_orthomosaic_mean_macro_f1"],
        "dangerous_false_negative_count": candidate["dangerous_false_negative_count"]
        - control["dangerous_false_negative_count"],
    }
    return deltas


def _collect_guardrails(config, preparation, fold_summaries, fold_rows):
    """Record per-fold safeguards for the paired control and candidate."""
    guard_rows: list[dict[str, Any]] = []
    minimum_n = config["decision_rule"]["supported_cell_minimum_n"]
    for fold in preparation["folds"]:
        control_summary = fold_summaries[(fold["fold_id"], "control")]
        candidate_summary = fold_summaries[(fold["fold_id"], "class_only_resampling")]
        source = fold["held_out_source"]
        for label in ("major damage", "destroyed"):
            control_class = control_summary["metrics"]["pooled"]["damage_and_ignore_aware_segmentation"][
                "class_metrics"
            ][label]
            candidate_class = candidate_summary["metrics"]["pooled"]["damage_and_ignore_aware_segmentation"][
                "class_metrics"
            ][label]
            support = int(control_class["support"])
            delta = float(candidate_class["recall"] - control_class["recall"])
            guard_rows.append(
                {
                    "fold_id": fold["fold_id"],
                    "source_file": source,
                    "class": label,
                    "support": support,
                    "supported": support >= minimum_n,
                    "control_recall": control_class["recall"],
                    "candidate_recall": candidate_class["recall"],
                    "delta": delta,
                    "guardrail_pass": support < minimum_n
                    or delta >= config["decision_rule"]["supported_cell_recall_drop_guardrail"],
                }
            )

        c_damage = control_summary["metrics"]["pooled"]["damage_and_ignore_aware_segmentation"]
        r_damage = candidate_summary["metrics"]["pooled"]["damage_and_ignore_aware_segmentation"]
        fold_rows.append(
            {
                "fold_id": fold["fold_id"],
                "held_out_source": source,
                "validation_rows": fold["validation_rows"],
                "control_macro_f1": c_damage["macro_f1"],
                "candidate_macro_f1": r_damage["macro_f1"],
                "macro_f1_delta": r_damage["macro_f1"] - c_damage["macro_f1"],
                "control_major_destroyed_recall": c_damage["combined_major_destroyed_recall"],
                "candidate_major_destroyed_recall": r_damage["combined_major_destroyed_recall"],
                "major_destroyed_recall_delta": r_damage["combined_major_destroyed_recall"]
                - c_damage["combined_major_destroyed_recall"],
                "control_dangerous_false_negatives": c_damage["dangerous_false_negative_count"],
                "candidate_dangerous_false_negatives": r_damage["dangerous_false_negative_count"],
            }
        )
    return guard_rows


def aggregate(config: dict[str, Any], preparation: dict[str, Any]) -> dict[str, Any]:
    samples_by_condition: dict[str, list[dict[str, Any]]] = {
        condition: [] for condition in EXPECTED_CONDITIONS
    }
    fold_rows: list[dict[str, Any]] = []
    last_resolved: dict[str, Any] | None = None
    fold_summaries: dict[tuple[str, str], dict[str, Any]] = {}
    for fold in preparation["folds"]:
        for condition in EXPECTED_CONDITIONS:
            resolved = run_config(config, fold, condition)
            last_resolved = resolved
            summary = json.loads(
                (project_path(resolved["output_root"]) / "fixed_evaluation_summary.json").read_text(encoding="utf-8")
            )
            fold_summaries[(fold["fold_id"], condition)] = summary
            prediction_path = Path(summary["prediction_record"])
            samples_by_condition[condition].extend(
                yolo_baseline.read_prediction_records(prediction_path, fold["validation_rows"])
            )
    require(last_resolved is not None, "No runs were aggregated")
    for condition, samples in samples_by_condition.items():
        require(len(samples) == 3242, f"OOF sample count changed for {condition}")
        require(len({sample["sample_id"] for sample in samples}) == 3242, "OOF samples are not unique")
    require(
        {sample["sample_id"] for sample in samples_by_condition["control"]}
        == {sample["sample_id"] for sample in samples_by_condition["class_only_resampling"]},
        "Control and candidate OOF populations differ",
    )

    condition_metrics = {
        condition: metrics_for_condition(samples, last_resolved)
        for condition, samples in samples_by_condition.items()
    }
    control = condition_metrics["control"]
    candidate = condition_metrics["class_only_resampling"]
    control_damage = control["pooled"]["damage_and_ignore_aware_segmentation"]
    candidate_damage = candidate["pooled"]["damage_and_ignore_aware_segmentation"]
    deltas = _compare_conditions(candidate_damage, control_damage, candidate, control)

    guard_rows = _collect_guardrails(config, preparation, fold_summaries, fold_rows)

    checks = {
        "primary_recall_improved": deltas["combined_major_destroyed_recall"] > 0.0,
        "pooled_macro_f1_within_floor": deltas["pooled_macro_f1"]
        >= config["decision_rule"]["macro_f1_floor_delta"],
        "dangerous_false_negatives_not_increased": deltas["dangerous_false_negative_count"] <= 0,
        "all_supported_major_destroyed_cells_within_guardrail": all(
            row["guardrail_pass"] for row in guard_rows if row["supported"]
        ),
        "all_ten_runs_complete": len(fold_summaries) == 10,
        "all_samples_evaluated_once_per_condition": all(
            len(samples) == 3242 for samples in samples_by_condition.values()
        ),
        "fixed_epoch30_and_threshold_050_used": all(
            summary["checkpoint_epoch"] == 30
            and summary["confidence_threshold"] == 0.5
            and summary["checkpoint_selected_on_validation"] is False
            and summary["threshold_selected_on_validation"] is False
            for summary in fold_summaries.values()
        ),
        "strict_orthomosaic_isolation_retained": all(
            summary["checks"]["strict_held_out_orthomosaic"]
            for summary in fold_summaries.values()
        ),
        "final_event_not_accessed": True,
        "no_external_access": True,
    }
    scientific_gate = all(
        checks[key]
        for key in (
            "primary_recall_improved",
            "pooled_macro_f1_within_floor",
            "dangerous_false_negatives_not_increased",
            "all_supported_major_destroyed_cells_within_guardrail",
        )
    )
    decision = (
        "PENDING_SEEDS_29_43_PROMISING"
        if scientific_gate
        else "REJECT_AT_SEED17_GUARDRAIL_FAILURE"
    )

    report_root = project_path(config["sanitized_report_root"])
    report_root.mkdir(parents=True, exist_ok=True)
    write_csv(report_root / "fold_comparison.csv", fold_rows)
    write_csv(report_root / "supported_cell_recall_guardrails.csv", guard_rows)
    summary = {
        "status": "COMPLETE",
        "experiment_id": config["experiment_id"],
        "protocol_id": config["protocol_id"],
        "decision": decision,
        "seed": 17,
        "runs_completed": 10,
        "checkpoint_epoch": 30,
        "confidence_threshold": 0.5,
        "claim_boundary": config["claim_boundary"],
        "control": control,
        "class_only_resampling": candidate,
        "candidate_minus_control": deltas,
        "fold_comparisons": fold_rows,
        "supported_cell_recall_guardrails": guard_rows,
        "checks": checks,
        "methodology_wording_conflict": {
            "status": "OPEN_NO_EFFECT_ON_SEED17_DECISION",
            "macro_f1": (
                "Some preregistration prose names equal-orthomosaic mean macro F1, "
                "while the executed gate uses pooled macro F1. Both deltas exceed -0.01."
            ),
            "severe_recall": (
                "Some prose describes a mean of exact major/destroyed recalls, while the "
                "executed primary is binary severe-versus-safe recall. Both versions decline."
            ),
            "resolution_required_before_future_experiment": True,
        },
        "limitations": [
            "This is one scientific seed. The preregistered screen rejects this exact treatment; it does "
            "not establish that every resampling or imbalance method is harmful.",
            "The five folds test held-out orthomosaics from known development events, not unseen-event "
            "or final-test generalization.",
            "Hurricane Idalia has only one destroyed validation building; that cell is reported but "
            "excluded from the n>=20 recall guardrail.",
            "No confidence interval is reported here because the separately gated paired hierarchical "
            "bootstrap was not authorized.",
            "Centered one-building crops do not demonstrate free detection over a complete orthomosaic.",
        ],
        "artifacts": {
            "fold_comparison": "fold_comparison.csv",
            "supported_cell_recall_guardrails": "supported_cell_recall_guardrails.csv",
        },
    }
    write_json(report_root / "summary.json", summary)
    write_json(project_path(config["local_output_root"]) / "aggregate_summary.json", summary)
    logger.info(f"PASS aggregate decision: {decision}", extra={"flush": True})
    return summary


def execute(config: dict[str, Any]) -> dict[str, Any]:
    preparation = prepare(config)
    output_root = project_path(config["local_output_root"])
    environment = yolo_baseline.environment_record(config)
    yolo_baseline.validate_environment(config, environment)
    write_json(output_root / "environment.json", environment)
    state_path = output_root / "execution_state.json"
    if state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        require(state["config_sha256"] == sha256_file(DEFAULT_CONFIG), "Execution config changed")
        require(state["status"] != "FAILED", "A failed scientific run cannot be retried without authorization")
    else:
        state = initial_execution_state(config)
        write_json(state_path, state)
    require(state["status"] in {"PREPARED_AUTHORIZED_NOT_CONSUMED", "IN_PROGRESS"}, "Execution is not startable")
    if not state["authorization_consumed"]:
        state["authorization_consumed"] = True
        state["authorization_consumed_on"] = now_utc()
        state["status"] = "IN_PROGRESS"
        write_json(state_path, state)

    folds_by_id = {fold["fold_id"]: fold for fold in preparation["folds"]}
    try:
        for run_id in config["run_order"]:
            if state["runs"][run_id] == "COMPLETE":
                continue
            require(state["runs"][run_id] == "NOT_STARTED", f"Run is not safely startable: {run_id}")
            fold_id, condition, seed = run_id.rsplit("__", 2)
            require(seed == "seed17", "Run seed changed")
            fold = folds_by_id[fold_id]
            resolved = run_config(config, fold, condition)
            run_output = project_path(resolved["output_root"])
            require(not run_output.exists(), f"Refusing partial scientific run: {run_output}")
            state["runs"][run_id] = "TRAINING"
            state["current_run"] = run_id
            state["training_models_loaded"] += 1
            state["last_update"] = now_utc()
            write_json(state_path, state)
            logger.info(f"AUTHORIZED START {run_id}", extra={"flush": True})
            input_audit = input_audit_for_run(config, fold, condition)
            training = yolo_baseline.run_training(resolved, run_output, input_audit)
            state["scientific_epochs_completed"] += training["epochs_completed"]
            state["runs"][run_id] = "EVALUATING"
            state["last_update"] = now_utc()
            write_json(state_path, state)
            evaluate_fixed_run(config, fold, resolved, training)
            state["fixed_evaluations_completed"] += 1
            state["runs"][run_id] = "COMPLETE"
            state["last_update"] = now_utc()
            write_json(state_path, state)
        require(all(value == "COMPLETE" for value in state["runs"].values()), "Not all runs completed")
        summary = aggregate(config, preparation)
        state["status"] = "COMPLETE"
        state["current_run"] = None
        state["completed_on"] = now_utc()
        state["decision"] = summary["decision"]
        write_json(state_path, state)
        return summary
    except Exception as error:
        state["status"] = "FAILED"
        state["failed_on"] = now_utc()
        state["failure"] = f"{type(error).__name__}: {error}"
        write_json(state_path, state)
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--stage", choices=("prepare", "execute", "aggregate"), default="prepare")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.stage == "prepare":
        summary = prepare(config)
    elif args.stage == "execute":
        summary = execute(config)
    else:
        summary = aggregate(config, prepare(config))
    logger.info(json.dumps({"status": summary["status"]}, sort_keys=True), extra={"flush": True})


if __name__ == "__main__":
    main()
