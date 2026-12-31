#!/usr/bin/env python3
"""Train and evaluate the full phase-9 YOLOv8n-seg UAV baseline."""

from __future__ import annotations

import argparse
import csv
import gc
import gzip
import hashlib
import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import matplotlib

from uavdamage._logging import get_logger

logger = get_logger(__name__)

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import psutil
import torch
import yaml
from PIL import Image, ImageDraw
from ultralytics import YOLO, __version__ as ultralytics_version, settings

from uavdamage import _platform
from uavdamage._paths import ROOT
from uavdamage.validity.validate_yolov8_uav_final_event_seal import audit_manifest, load_seal
from uavdamage.reporting.yolov8_uav_phase9_metrics import (
    CLASS_NAMES,
    average_precision_metrics,
    detection_calibration,
    detection_precision_recall,
    equal_group_macro_f1,
    filtered_samples,
    threshold_metrics,
)
from uavdamage.validity.yolov8_uav_validity import (
    ValiditySegmentationTrainer,
    set_phase11_dataset_epoch,
)


DEFAULT_CONFIG = ROOT / "configs/yolov8_uav_phase9_baseline.json"
REQUIRED_LOSS_COLUMNS = {
    "train/box_loss",
    "train/seg_loss",
    "train/cls_loss",
    "train/dfl_loss",
    "val/box_loss",
    "val/seg_loss",
    "val/cls_loss",
    "val/dfl_loss",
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


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        require(bool(rows), f"Cannot infer CSV fields for empty rows: {path}")
        fieldnames = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    require(config["phase"] == 9, "Unexpected phase")
    require(config["experiment_id"] == "Y8-UAV-B00", "Unexpected baseline ID")
    require(config["protocol_id"] == "Y8-UAV-PROTOCOL-v1", "Unexpected protocol")
    require(config["dataset_id"] == "Y8-UAV-DATASET-v1", "Unexpected dataset")
    require(config["status"] in {"IN_PROGRESS", "COMPLETE"}, "Invalid phase-9 status")
    training = config["training"]
    require(training["epochs"] == 30, "The baseline must run exactly 30 epochs")
    require(training["imgsz"] == 96, "The baseline must use 96x96 input")
    require(training["batch"] == 16, "The baseline must use batch 16")
    require(training["seed"] == 17, "The baseline screen seed must be 17")
    require(training["patience"] == 0, "Early stopping must remain disabled")
    require(training["save_period"] == 1, "Every epoch checkpoint must be saved")
    require(config["environment"]["device"] == "cpu", "Phase 9 must use the approved CPU backend")
    require(training["amp"] is False, "CPU automatic mixed precision must be disabled")
    require(training["deterministic"] is True, "Deterministic mode must remain enabled")
    require(
        all(float(value) == 0.0 for value in training["augmentation"].values()),
        "At least one baseline augmentation is enabled",
    )
    thresholds = config["evaluation"]["confidence_thresholds"]
    require(thresholds == [round(value / 100, 2) for value in range(5, 100, 5)], "Threshold grid changed")
    require(config["evaluation"]["instance_match_mask_iou"] == 0.5, "Mask match IoU changed")
    return config


def environment_record(config: dict[str, Any]) -> dict[str, Any]:
    weights = project_path(config["weights"]["local_path"])
    return {
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "ultralytics": ultralytics_version,
        "torch": torch.__version__,
        "torchvision": importlib.metadata.version("torchvision"),
        "numpy": importlib.metadata.version("numpy"),
        "opencv_python": importlib.metadata.version("opencv-python"),
        "pillow": importlib.metadata.version("Pillow"),
        "weights_path": str(weights),
        "weights_size_bytes": weights.stat().st_size,
        "weights_sha256": sha256_file(weights),
        "dependency_lock_sha256": sha256_file(project_path(config["environment"]["lock_file"])),
    }


def validate_environment(config: dict[str, Any], record: dict[str, Any]) -> None:
    for name in ("python", "ultralytics", "torch", "torchvision"):
        require(record[name] == config["environment"][name], f"Unexpected {name}: {record[name]}")
    require(record["weights_size_bytes"] == config["weights"]["size_bytes"], "Wrong weight size")
    require(record["weights_sha256"] == config["weights"]["sha256"], "Wrong weight digest")


def validate_inputs(config: dict[str, Any]) -> tuple[list[dict[str, str]], dict[str, Any]]:
    summary_path = project_path(config["dataset_summary"])
    manifest_path = project_path(config["materialized_manifest"])
    dataset_yaml_path = project_path(config["dataset_yaml"])
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    require(
        summary["core_dataset_fingerprint_sha256"] == config["expected_dataset_sha256"],
        "Dataset fingerprint changed",
    )
    require(
        summary["effective_assignment_fingerprint_sha256"] == config["expected_effective_assignment_sha256"],
        "Effective assignment fingerprint changed",
    )
    require(
        sha256_file(manifest_path) == config["expected_materialized_manifest_sha256"],
        "Materialized manifest changed",
    )
    require(all(summary["checks"].values()), "A phase-7 dataset check is no longer passing")
    rows = read_csv(manifest_path)
    counts = Counter(row["future_split"] for row in rows)
    expected = config["expected_counts"]
    require(len(rows) == expected["total"], "Unexpected materialized row count")
    require(
        counts == {"TRAIN": expected["train"], "VALIDATION": expected["validation"]}, "Unexpected split counts"
    )
    require(len({row["source_file"] for row in rows}) == expected["sources"], "Unexpected source count")
    validation_cells = {
        (row["source_file"], row["class_id"]) for row in rows if row["future_split"] == "VALIDATION"
    }
    require(
        len(validation_cells) == expected["validation_source_class_cells"],
        "Validation source/class cells changed",
    )
    for row in rows:
        require(row["augmentation_applied"] == "False", "Augmented sample entered phase 9")
        require(row["dark_rgb_validity_used"] == "False", "Dark-RGB validity heuristic reappeared")
        require(row["global_auto_contrast_applied"] == "False", "Rejected auto-contrast reappeared")
        require(row["median_3x3_applied"] == "False", "Rejected median denoising reappeared")
    train = [row for row in rows if row["future_split"] == "TRAIN"]
    validation = [row for row in rows if row["future_split"] == "VALIDATION"]
    for field in ("sample_id", "building_group_id", "split_group_id"):
        require(
            not {row[field] for row in train} & {row[field] for row in validation},
            f"Train/validation leakage in {field}",
        )
    seal, rules = load_seal(project_path(config["final_event_seal"]))
    final_event_audit = audit_manifest(manifest_path, rules)
    dataset_yaml = yaml.safe_load(dataset_yaml_path.read_text(encoding="utf-8"))
    require(
        Path(dataset_yaml["path"]).resolve() == dataset_yaml_path.parent.resolve(), "Dataset YAML root changed"
    )
    require(dataset_yaml["names"] == CLASS_NAMES, "Dataset class map changed")
    require((dataset_yaml_path.parent / dataset_yaml["train"]).is_dir(), "Training image directory is missing")
    require((dataset_yaml_path.parent / dataset_yaml["val"]).is_dir(), "Validation image directory is missing")
    return rows, {
        "status": "PASS",
        "dataset_summary_sha256": sha256_file(summary_path),
        "materialized_manifest_sha256": sha256_file(manifest_path),
        "dataset_yaml_sha256": sha256_file(dataset_yaml_path),
        "counts": dict(counts),
        "total": len(rows),
        "source_count": len({row["source_file"] for row in rows}),
        "validation_source_class_cells": len(validation_cells),
        "zero_augmentation": True,
        "zero_cross_role_sample_building_and_split_groups": True,
        "final_event_seal_id": seal["seal_id"],
        "final_event_audit": final_event_audit,
        "source_data_reads_from_final_event": 0,
    }


class RuntimeMonitor:
    def __init__(self) -> None:
        self.train_started: float | None = None
        self.val_started: float | None = None
        self.train_seconds: list[float] = []
        self.validation_seconds: list[float] = []
        self.peak_rss_bytes = 0

    def sample(self, _context: Any) -> None:
        self.peak_rss_bytes = max(self.peak_rss_bytes, psutil.Process().memory_info().rss)

    def on_train_epoch_start(self, context: Any) -> None:
        self.train_started = time.perf_counter()
        self.sample(context)

    def on_train_batch_end(self, context: Any) -> None:
        self.sample(context)

    def on_train_epoch_end(self, context: Any) -> None:
        self.sample(context)
        require(self.train_started is not None, "Missing train start timestamp")
        self.train_seconds.append(time.perf_counter() - self.train_started)

    def on_val_start(self, context: Any) -> None:
        self.val_started = time.perf_counter()
        self.sample(context)

    def on_val_batch_end(self, context: Any) -> None:
        self.sample(context)

    def on_val_end(self, context: Any) -> None:
        self.sample(context)
        require(self.val_started is not None, "Missing validation start timestamp")
        self.validation_seconds.append(time.perf_counter() - self.val_started)


def serializable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [serializable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): serializable(item) for key, item in value.items()}
    return str(value)


def training_arguments(config: dict[str, Any], output_root: Path) -> dict[str, Any]:
    fixed = config["training"]
    arguments = {
        "data": str(project_path(config["dataset_yaml"]).resolve()),
        "epochs": fixed["epochs"],
        "imgsz": fixed["imgsz"],
        "batch": fixed["batch"],
        "device": config["environment"]["device"],
        "workers": fixed["workers"],
        "project": str((output_root / "training").resolve()),
        "name": fixed["run_name"],
        "exist_ok": False,
        "pretrained": fixed["pretrained"],
        "optimizer": fixed["optimizer"],
        "seed": fixed["seed"],
        "deterministic": fixed["deterministic"],
        "patience": fixed["patience"],
        "save": fixed["save"],
        "save_period": fixed["save_period"],
        "cache": fixed["cache"],
        "rect": fixed["rect"],
        "cos_lr": False,
        "close_mosaic": 0,
        "resume": False,
        "amp": fixed["amp"],
        "fraction": 1.0,
        "profile": False,
        "compile": False,
        "overlap_mask": fixed["overlap_mask"],
        "mask_ratio": fixed["mask_ratio"],
        "val": True,
        "plots": fixed["plots"],
        "verbose": True,
    }
    arguments.update(fixed["augmentation"])
    return arguments


def augmentation_profile(config: dict[str, Any]) -> dict[str, Any] | None:
    """Return the registered custom train-only augmentation, if any."""

    profile = config.get("phase11_augmentation")
    if profile is None:
        return None
    require(config.get("phase") == 11, "Custom augmentation is only allowed in phase 11")
    scope = profile.get("application_scope", "train_only")
    if scope == "train_and_validation":
        require(
            profile.get("family")
            in {
                "p02_global_autocontrast",
                "p03_median3_b00",
                "p04_masked_building_b00",
                "p09_exterior_blur",
                "p09_exterior_attenuation",
                "p09_exterior_attenuation_b00",
            },
            "Only registered deterministic preprocessing may touch validation inputs",
        )
        require(profile.get("train_only") is False, "Deterministic preprocessing scope is inconsistent")
        expected_validation = (
            "same deterministic transform"
            if profile.get("family")
            in {
                "p02_global_autocontrast",
                "p03_median3_b00",
                "p04_masked_building_b00",
            }
            else "same_deterministic_transform"
        )
        require(
            profile.get("validation_preprocessing") == expected_validation,
            "Deterministic validation preprocessing changed",
        )
    else:
        require(scope == "train_only", "Unknown phase-11 application scope")
        require(profile.get("train_only") is True, "Phase-11 augmentation must be train-only")
        require(
            profile.get("validation_augmentation") == "none",
            "Phase-11 validation must remain unaugmented",
        )
    if "protocol_version" in profile:
        if profile.get("family") == "p02_global_autocontrast":
            from uavdamage.experiments.yolo.phase11.yolov8_uav_phase11_p02_autocontrast import validate_profile
        elif profile.get("family") == "p03_median3_b00":
            from uavdamage.experiments.yolo.phase11.yolov8_uav_phase11_p03_median3 import validate_profile
        elif profile.get("family") == "p04_masked_building_b00":
            from uavdamage.experiments.yolo.phase11.yolov8_uav_phase11_p04_mask import validate_profile
        elif profile.get("family") == "p09_exterior_attenuation_b00":
            from uavdamage.experiments.yolo.phase11.yolov8_uav_phase11_p09_attenuated import validate_profile
        elif profile.get("family") == "balanced_class_source_sampling_r160":
            from uavdamage.experiments.yolo.yolov8_uav_balanced_sampling import validate_profile
        elif (
            profile.get("family")
            == "class_only_tempered_sampling_orthomosaic_looo"
        ):
            from uavdamage.experiments.yolo.yolov8_uav_class_only_sampling import validate_profile
        elif profile.get("family") in {
            "a01_flips_hv_r160",
            "a01_safe_small_rotation_r160",
            "a07_gaussian_noise_r160",
        }:
            from uavdamage.experiments.yolo.confirmation.yolov8_uav_advisor_augmentations import validate_profile
        else:
            from uavdamage.experiments.yolo.phase11.yolov8_uav_phase11_frozen_transforms import validate_profile

        validate_profile(profile)
    return profile


def training_uses_zero_augmentation(config: dict[str, Any]) -> bool:
    return augmentation_profile(config) is None and all(
        float(value) == 0.0
        for value in config["training"]["augmentation"].values()
    )


def trainer_class_for_config(config: dict[str, Any]):
    """Bind one phase-11 profile without changing other runs or workers."""

    profile = augmentation_profile(config)
    if profile is None:
        return ValiditySegmentationTrainer

    class RegisteredPhase11Trainer(ValiditySegmentationTrainer):
        pass

    RegisteredPhase11Trainer.augmentation_profile = profile
    RegisteredPhase11Trainer.__name__ = (
        f"Phase11{str(profile['family']).title().replace('_', '')}Trainer"
    )
    return RegisteredPhase11Trainer


def normalized_results(path: Path, expected_epochs: int = 30) -> list[dict[str, float]]:
    raw_rows = read_csv(path)
    require(len(raw_rows) == expected_epochs, f"Expected {expected_epochs} result rows, found {len(raw_rows)}")
    rows = []
    for raw in raw_rows:
        normalized = {key.strip(): value for key, value in raw.items()}
        require(REQUIRED_LOSS_COLUMNS <= normalized.keys(), "Required train/validation losses are missing")
        row = {key: float(value) for key, value in normalized.items() if value not in {"", None}}
        row["train/component_sum_loss"] = sum(row[f"train/{name}_loss"] for name in ("box", "seg", "cls", "dfl"))
        row["val/component_sum_loss"] = sum(row[f"val/{name}_loss"] for name in ("box", "seg", "cls", "dfl"))
        rows.append(row)
    return rows


def result_epoch_count_without_model_metrics(path: Path, expected_epochs: int) -> int:
    """Verify timing completion without extracting model-quality columns."""

    with path.open("r", encoding="utf-8", newline="") as handle:
        row_count = sum(1 for _ in csv.reader(handle)) - 1
    require(
        row_count == expected_epochs,
        f"Expected {expected_epochs} result rows, found {row_count}",
    )
    return row_count


def expected_checkpoints(run_dir: Path, epochs: int) -> list[Path]:
    weights = run_dir / "weights"
    return [weights / f"epoch{index}.pt" for index in range(epochs)]


def run_training(config: dict[str, Any], output_root: Path, input_audit: dict[str, Any]) -> dict[str, Any]:
    run_dir = output_root / "training" / config["training"]["run_name"]
    completion_path = output_root / "training_complete.json"
    model_metrics_prohibited = bool(config.get("phase11_candidate", {}).get("model_metrics_prohibited", False))
    if completion_path.is_file():
        completion = json.loads(completion_path.read_text(encoding="utf-8"))
        require(completion["status"] == "PASS", "Existing training completion record did not pass")
        require(
            Path(completion["run_directory"]).resolve() == run_dir.resolve(), "Existing run directory changed"
        )
        if model_metrics_prohibited:
            result_epoch_count_without_model_metrics(run_dir / "results.csv", config["training"]["epochs"])
        else:
            normalized_results(run_dir / "results.csv", config["training"]["epochs"])
        require(
            all(path.is_file() for path in expected_checkpoints(run_dir, config["training"]["epochs"])),
            "An epoch checkpoint is missing",
        )
        logger.info(
            f"REUSE completed phase-{config['phase']} training for {config['experiment_id']}",
            extra={"flush": True},
        )
        return completion
    require(not run_dir.exists(), f"Refusing to overwrite incomplete or unregistered run: {run_dir}")

    settings.update({"sync": False})
    monitor = RuntimeMonitor()
    model = YOLO(str(project_path(config["weights"]["local_path"])))
    require(model.task == "segment", f"Unexpected model task: {model.task}")
    model.add_callback("on_train_epoch_start", monitor.on_train_epoch_start)
    model.add_callback("on_train_batch_end", monitor.on_train_batch_end)
    model.add_callback("on_train_epoch_end", monitor.on_train_epoch_end)
    model.add_callback("on_val_start", monitor.on_val_start)
    model.add_callback("on_val_batch_end", monitor.on_val_batch_end)
    model.add_callback("on_val_end", monitor.on_val_end)
    if augmentation_profile(config) is not None:
        model.add_callback("on_train_epoch_start", set_phase11_dataset_epoch)

    logger.info(
        f"START phase-{config['phase']} full training for "
        f"{config['experiment_id']}: {config['training']['epochs']} epochs on CPU",
        extra={"flush": True},
    )
    wall_started = time.perf_counter()
    model.train(
        trainer=trainer_class_for_config(config),
        **training_arguments(config, output_root),
    )
    wall_seconds = time.perf_counter() - wall_started
    trainer = model.trainer
    actual_run_dir = Path(trainer.save_dir)
    require(actual_run_dir.resolve() == run_dir.resolve(), "Unexpected Ultralytics output directory")
    results_path = run_dir / "results.csv"
    if model_metrics_prohibited:
        epochs_completed = result_epoch_count_without_model_metrics(results_path, config["training"]["epochs"])
    else:
        epochs_completed = len(normalized_results(results_path, config["training"]["epochs"]))
    epoch_checkpoints = expected_checkpoints(run_dir, config["training"]["epochs"])
    require(all(path.is_file() for path in epoch_checkpoints), "Every-epoch checkpoint requirement failed")
    require((run_dir / "weights" / "last.pt").is_file(), "Missing last.pt")
    require((run_dir / "weights" / "best.pt").is_file(), "Missing best.pt")
    require(str(trainer.device) == "cpu", f"Training used unexpected device: {trainer.device}")
    resolved = serializable(vars(trainer.args))
    for name, value in config["training"]["augmentation"].items():
        require(float(resolved[name]) == float(value), f"Resolved augmentation changed: {name}")
    require(resolved["amp"] is False, "Resolved CPU AMP is not false")
    require(resolved["device"] == "cpu", "Resolved device is not CPU")
    profile = augmentation_profile(config)
    zero_augmentation = training_uses_zero_augmentation(config)
    completion = {
        "status": "PASS",
        "experiment_id": config["experiment_id"],
        "run_id": config["run_id"],
        "run_directory": str(run_dir),
        "results_csv": str(results_path),
        "results_csv_sha256": sha256_file(results_path),
        "epochs_completed": epochs_completed,
        "epoch_checkpoint_count": len(epoch_checkpoints),
        "best_checkpoint": str(run_dir / "weights" / "best.pt"),
        "last_checkpoint": str(run_dir / "weights" / "last.pt"),
        "resolved_training_arguments": resolved,
        "optimizer": type(trainer.optimizer).__name__,
        "timing": {
            "total_wall_seconds": wall_seconds,
            "total_wall_minutes": wall_seconds / 60.0,
            "train_epoch_seconds": monitor.train_seconds,
            "validation_pass_seconds": monitor.validation_seconds,
            "mean_train_epoch_seconds": float(np.mean(monitor.train_seconds)),
            "mean_validation_pass_seconds": float(np.mean(monitor.validation_seconds)),
        },
        "memory": {
            "peak_process_rss_bytes_sampled": monitor.peak_rss_bytes,
            "peak_process_rss_bytes_resource": _platform.peak_rss_native(),
        },
        "input_audit_sha256": hashlib.sha256(
            json.dumps(input_audit, sort_keys=True).encode("utf-8")
        ).hexdigest(),
        "zero_augmentation": zero_augmentation,
        "registered_augmentation_profile": profile,
        "model_metrics_extracted": not model_metrics_prohibited,
        "alpha_validity_loss_adapter": "MaskedV8SegmentationLoss",
    }
    write_json(completion_path, completion)
    logger.info(
        f"PASS phase-{config['phase']} training for {config['experiment_id']} "
        f"in {wall_seconds / 60.0:.2f} minutes",
        extra={"flush": True},
    )
    return completion


def parse_yolo_polygon(path: Path, input_size: int) -> tuple[int, np.ndarray]:
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    require(len(lines) == 1, f"Expected one instance label: {path}")
    tokens = lines[0].split()
    require(len(tokens) >= 7 and len(tokens) % 2 == 1, f"Malformed YOLO polygon: {path}")
    class_id = int(tokens[0])
    values = [float(value) for value in tokens[1:]]
    points = [
        (values[index] * input_size, values[index + 1] * input_size)
        for index in range(0, len(values), 2)
    ]
    image = Image.new("L", (input_size, input_size), 0)
    ImageDraw.Draw(image).polygon(points, fill=1)
    return class_id, np.asarray(image, dtype=bool)


def prepare_evaluation_targets(config: dict[str, Any], output_root: Path) -> tuple[Path, dict[str, Any]]:
    target_config = config["evaluation"]["target_rasterization"]
    reference_root_value = target_config.get("reference_root")
    if reference_root_value is not None:
        reference_root = project_path(reference_root_value)
        reference_summary_path = reference_root / "summary.json"
        require(reference_summary_path.is_file(), "Reference target rasterization summary is missing")
        summary = json.loads(reference_summary_path.read_text(encoding="utf-8"))
        expected_count = int(target_config["expected_validation_masks"])
        require(summary["status"] == "PASS", "Reference target rasterization did not pass")
        require(
            summary["pillow"] == target_config["required_pillow_version"],
            "Reference target Pillow version changed",
        )
        require(summary["mask_count"] == expected_count, "Reference target mask count changed")
        require(summary["exact_manifest_pixel_counts"] is True, "Reference target pixel counts were not exact")
        require(
            summary["combined_mask_sha256"] == target_config["required_combined_mask_sha256"],
            "Reference target rasterization registry changed",
        )
        records = summary["records"]
        require(len(records) == expected_count, "Reference target record count changed")
        require(
            len({record["sample_id"] for record in records}) == expected_count,
            "Reference target sample IDs are not unique",
        )
        require(
            len(list(reference_root.glob("*.png"))) == expected_count,
            "A reference evaluation target mask is missing",
        )
        for record in records:
            mask_path = reference_root / f"{record['sample_id']}.png"
            require(mask_path.is_file(), f"Reference target mask is missing: {record['sample_id']}")
            require(
                sha256_file(mask_path) == record["mask_sha256"],
                f"Reference target mask changed: {record['sample_id']}",
            )
        audited_summary = dict(summary)
        audited_summary["reference_reuse_audited"] = True
        audited_summary["reference_target_root"] = str(reference_root_value)
        return reference_root, audited_summary
    target_root = output_root / "evaluation_targets"
    summary_path = target_root / "summary.json"
    expected_count = int(target_config["expected_validation_masks"])
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        require(summary["status"] == "PASS", "Existing target rasterization did not pass")
        require(summary["pillow"] == target_config["required_pillow_version"], "Target Pillow version changed")
        require(summary["mask_count"] == expected_count, "Target mask count changed")
        require(summary["exact_manifest_pixel_counts"] is True, "Target pixel counts were not exact")
        require(
            len(list(target_root.glob("*.png"))) == expected_count,
            "An evaluation target mask is missing",
        )
        return target_root, summary
    if target_root.exists():
        shutil.rmtree(target_root)
    python_executable = shutil.which(target_config["python_command"])
    require(python_executable is not None, "The phase-7 target rasterizer interpreter is unavailable")
    helper = ROOT / "uavdamage/data/materialize_yolov8_uav_evaluation_targets.py"
    completed = subprocess.run(
        [
            python_executable,
            str(helper),
            "--manifest",
            str(project_path(config["materialized_manifest"])),
            "--output-dir",
            str(target_root),
            "--required-pillow-version",
            target_config["required_pillow_version"],
            "--expected-count",
            str(expected_count),
            "--input-size",
            str(config["training"]["imgsz"]),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    require(
        completed.returncode == 0,
        f"Exact phase-7 target rasterization failed:\n{completed.stdout}\n{completed.stderr}",
    )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    require(summary["status"] == "PASS", "Target rasterization did not pass")
    return target_root, summary


def mask_box(mask: np.ndarray) -> list[float]:
    y_values, x_values = np.nonzero(mask)
    require(bool(len(x_values)), "Cannot calculate a box for an empty target mask")
    return [float(x_values.min()), float(y_values.min()), float(x_values.max() + 1), float(y_values.max() + 1)]


def box_iou(first: Iterable[float], second: Iterable[float]) -> float:
    left = list(float(value) for value in first)
    right = list(float(value) for value in second)
    intersection_width = max(0.0, min(left[2], right[2]) - max(left[0], right[0]))
    intersection_height = max(0.0, min(left[3], right[3]) - max(left[1], right[1]))
    intersection = intersection_width * intersection_height
    first_area = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    second_area = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    return (
        float(intersection / (first_area + second_area - intersection))
        if first_area + second_area - intersection
        else 0.0
    )


def mask_statistics(predicted: np.ndarray, target: np.ndarray, validity: np.ndarray) -> dict[str, float | int]:
    predicted = np.asarray(predicted, dtype=bool)
    target = np.asarray(target, dtype=bool)
    validity = np.asarray(validity, dtype=bool)
    raw_intersection = int(np.logical_and(predicted, target).sum())
    raw_union = int(np.logical_or(predicted, target).sum())
    valid_predicted = np.logical_and(predicted, validity)
    valid_target = np.logical_and(target, validity)
    intersection = int(np.logical_and(valid_predicted, valid_target).sum())
    union = int(np.logical_or(valid_predicted, valid_target).sum())
    predicted_count = int(valid_predicted.sum())
    target_count = int(valid_target.sum())
    valid_background_predicted = np.logical_and(~predicted, validity)
    valid_background_target = np.logical_and(~target, validity)
    background_intersection = int(
        np.logical_and(valid_background_predicted, valid_background_target).sum()
    )
    background_union = int(
        np.logical_or(valid_background_predicted, valid_background_target).sum()
    )
    return {
        "mask_iou_raw": float(raw_intersection / raw_union) if raw_union else 1.0,
        "mask_iou_ignore": float(intersection / union) if union else 1.0,
        "background_iou_ignore": (
            float(background_intersection / background_union) if background_union else 1.0
        ),
        "dice_ignore": (
            float(2.0 * intersection / (predicted_count + target_count))
            if predicted_count + target_count
            else 1.0
        ),
        "predicted_valid_pixels": predicted_count,
        "target_valid_pixels": target_count,
    }


def evaluation_image_path(
    row: dict[str, str], config: dict[str, Any], phase7_root: Path
) -> Path:
    """Resolve either the frozen B00 image or registered deterministic input."""

    evaluation_root = config.get("evaluation_image_root")
    if evaluation_root is None:
        return phase7_root / row["image_path"]
    path = project_path(evaluation_root) / f"{row['sample_id']}.png"
    require(path.is_file(), f"Registered evaluation image is missing: {path}")
    return path


def target_record(
    row: dict[str, str], config: dict[str, Any], target_root: Path
) -> tuple[dict[str, Any], Path]:
    phase7_root = project_path(config["materialized_manifest"]).parent
    image_path = evaluation_image_path(row, config, phase7_root)
    validity_path = phase7_root / row["validity_path"]
    class_id = int(row["class_id"])
    with Image.open(target_root / f"{row['sample_id']}.png") as image:
        require(image.mode == "L", "Evaluation target mask must use mode L")
        target_mask = np.asarray(image, dtype=np.uint8) > 0
    require(int(target_mask.sum()) == int(row["polygon_mask_pixel_count"]), "Target polygon rasterization changed")
    with Image.open(validity_path) as image:
        validity = np.asarray(image.convert("L"), dtype=np.uint8) > 0
    require(validity.shape == target_mask.shape, "Validity and target shapes differ")
    valid_background = int(np.logical_and(~target_mask, validity).sum())
    valid_count = int(validity.sum())
    record = {
        "sample_id": row["sample_id"],
        "source_file": row["source_file"],
        "event": row["event"],
        "imagery_modality": "UAS",
        "true_class_id": class_id,
        "true_label": CLASS_NAMES[class_id],
        "target_mask": target_mask,
        "validity": validity,
        "target_box": mask_box(target_mask),
        "empty_background_iou_ignore": float(valid_background / valid_count) if valid_count else 0.0,
        "predictions": [],
    }
    return record, image_path.resolve()


def compact_sample(sample: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in sample.items()
        if key not in {"target_mask", "validity", "target_box"}
    }


def write_prediction_records(path: Path, samples: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(str(path) + ".tmp")
    with gzip.open(temporary, "wt", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(json.dumps(compact_sample(sample), sort_keys=True) + "\n")
    temporary.replace(path)


def read_prediction_records(path: Path, expected_count: int) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        samples = [json.loads(line) for line in handle if line.strip()]
    require(len(samples) == expected_count, f"Unexpected prediction record count: {path}")
    require(len({sample["sample_id"] for sample in samples}) == expected_count, "Duplicate prediction sample IDs")
    return samples


def infer_checkpoint(
    checkpoint: Path,
    validation_rows: list[dict[str, str]],
    config: dict[str, Any],
    prediction_path: Path,
    target_root: Path,
    validation_image_list: Path,
) -> list[dict[str, Any]]:
    if prediction_path.is_file():
        return read_prediction_records(prediction_path, len(validation_rows))
    targets_and_paths = [target_record(row, config, target_root) for row in validation_rows]
    targets = [item[0] for item in targets_and_paths]
    image_paths = [str(item[1]) for item in targets_and_paths]
    targets_by_path = {
        str(Path(path).resolve()): target
        for target, path in zip(targets, image_paths, strict=True)
    }
    require(len(targets_by_path) == len(targets), "Validation image paths are not unique")
    evaluation = config["evaluation"]
    model = YOLO(str(checkpoint))
    results = model.predict(
        source=str(validation_image_list),
        stream=True,
        imgsz=config["training"]["imgsz"],
        batch=config["training"]["batch"],
        device="cpu",
        conf=evaluation["prediction_confidence_floor"],
        iou=evaluation["nms_iou"],
        max_det=evaluation["max_detections"],
        retina_masks=evaluation["retina_masks"],
        save=False,
        verbose=False,
    )
    observed = 0
    seen_paths: set[str] = set()
    for result in results:
        observed += 1
        result_path = str(Path(result.path).resolve())
        require(result_path in targets_by_path, f"Prediction returned an unknown image: {result_path}")
        require(result_path not in seen_paths, f"Prediction returned an image twice: {result_path}")
        seen_paths.add(result_path)
        target = targets_by_path[result_path]
        boxes = result.boxes
        masks = result.masks
        if len(boxes) == 0:
            require(masks is None or len(masks.data) == 0, "Masks exist without boxes")
            continue
        require(masks is not None, "Segmentation prediction has boxes without masks")
        predicted_masks = masks.data.detach().cpu().numpy() > 0.5
        require(predicted_masks.shape[0] == len(boxes), "Prediction box/mask count differs")
        require(tuple(predicted_masks.shape[1:]) == tuple(target["target_mask"].shape), "Prediction mask shape changed")
        confidences = boxes.conf.detach().cpu().tolist()
        classes = boxes.cls.detach().cpu().tolist()
        coordinates = boxes.xyxy.detach().cpu().tolist()
        for rank, (confidence, class_id, coordinates_xyxy, predicted_mask) in enumerate(
            zip(confidences, classes, coordinates, predicted_masks, strict=True), start=1
        ):
            target["predictions"].append(
                {
                    "rank": rank,
                    "class_id": int(class_id),
                    "label": CLASS_NAMES[int(class_id)],
                    "confidence": float(confidence),
                    "box_xyxy": [float(value) for value in coordinates_xyxy],
                    "box_iou": box_iou(coordinates_xyxy, target["target_box"]),
                    **mask_statistics(
                        predicted_mask,
                        target["target_mask"],
                        target["validity"],
                    ),
                }
            )
    require(observed == len(validation_rows), "Prediction generator returned the wrong number of images")
    require(seen_paths == set(targets_by_path), "At least one validation image was not predicted")
    write_prediction_records(prediction_path, targets)
    del model
    gc.collect()
    return [compact_sample(target) for target in targets]


def selection_row(
    epoch: int,
    confidence_threshold: float,
    samples: list[dict[str, Any]],
    ignore_ap: dict[str, Any],
    match_iou: float,
) -> dict[str, Any]:
    pooled = threshold_metrics(samples, confidence_threshold, match_iou)
    equal_source, source_values = equal_group_macro_f1(
        samples, "source_file", confidence_threshold, match_iou
    )
    equal_event, event_values = equal_group_macro_f1(
        samples, "event", confidence_threshold, match_iou
    )
    return {
        "epoch": epoch,
        "confidence_threshold": confidence_threshold,
        "equal_source_macro_f1": equal_source,
        "equal_event_macro_f1": equal_event,
        "pooled_macro_f1": pooled["macro_f1"],
        "pooled_weighted_f1": pooled["weighted_f1"],
        "pooled_balanced_accuracy": pooled["balanced_accuracy"],
        "combined_major_destroyed_recall": pooled["combined_major_destroyed_recall"],
        "major_recall": pooled["class_metrics"]["major damage"]["recall"],
        "destroyed_recall": pooled["class_metrics"]["destroyed"]["recall"],
        "minimum_major_destroyed_recall": pooled["minimum_major_destroyed_recall"],
        "building_coverage": pooled["building_coverage"],
        "missed_building_rate": pooled["missed_building_rate"],
        "dangerous_false_negative_count": pooled["dangerous_false_negative_count"],
        "ignore_aware_mask_map50": ignore_ap["map50"],
        "ignore_aware_mask_map50_95": ignore_ap["map50_95"],
        "source_macro_f1_json": json.dumps(source_values, sort_keys=True),
        "event_macro_f1_json": json.dumps(event_values, sort_keys=True),
    }


def select_authoritative_candidate(
    rows: list[dict[str, Any]], similar_primary_band: float
) -> tuple[dict[str, Any], dict[str, Any]]:
    require(bool(rows), "The checkpoint/threshold selection table is empty")
    best_primary = max(float(row["equal_source_macro_f1"]) for row in rows)
    shortlist = [
        row
        for row in rows
        if best_primary - float(row["equal_source_macro_f1"]) <= similar_primary_band + 1e-12
    ]
    selected = max(
        shortlist,
        key=lambda row: (
            float(row["combined_major_destroyed_recall"]),
            float(row["minimum_major_destroyed_recall"]),
            float(row["ignore_aware_mask_map50_95"]),
            -int(row["epoch"]),
            float(row["confidence_threshold"]),
        ),
    )
    return selected, {
        "primary_metric": "equal_source_macro_f1",
        "best_observed_primary": best_primary,
        "similar_primary_band": similar_primary_band,
        "shortlist_size": len(shortlist),
        "rule": [
            "retain candidates within 0.005 of the highest equal-source macro F1",
            "higher combined major-plus-destroyed recall",
            "higher minimum of exact major and destroyed recall",
            "higher ignore-aware mask mAP50-95",
            "earlier epoch",
            "higher confidence threshold",
        ],
        "selected_epoch": int(selected["epoch"]),
        "selected_confidence_threshold": float(selected["confidence_threshold"]),
        "ultralytics_best_pt_authoritative": False,
    }


def flatten_prediction_rows(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for sample in samples:
        if not sample["predictions"]:
            rows.append(
                {
                    "sample_id": sample["sample_id"],
                    "source_file": sample["source_file"],
                    "event": sample["event"],
                    "true_class_id": sample["true_class_id"],
                    "prediction_rank": "",
                    "predicted_class_id": "",
                    "confidence": "",
                    "box_iou": "",
                    "mask_iou_raw": "",
                    "mask_iou_ignore": "",
                    "dice_ignore": "",
                }
            )
            continue
        for prediction in sample["predictions"]:
            rows.append(
                {
                    "sample_id": sample["sample_id"],
                    "source_file": sample["source_file"],
                    "event": sample["event"],
                    "true_class_id": sample["true_class_id"],
                    "prediction_rank": prediction["rank"],
                    "predicted_class_id": prediction["class_id"],
                    "confidence": prediction["confidence"],
                    "box_iou": prediction["box_iou"],
                    "mask_iou_raw": prediction["mask_iou_raw"],
                    "mask_iou_ignore": prediction["mask_iou_ignore"],
                    "dice_ignore": prediction["dice_ignore"],
                }
            )
    return rows


def detailed_slice(
    samples: list[dict[str, Any]],
    confidence_threshold: float,
    config: dict[str, Any],
) -> dict[str, Any]:
    evaluation = config["evaluation"]
    match_iou = evaluation["instance_match_mask_iou"]
    thresholds = evaluation["ap_iou_thresholds"]
    threshold = threshold_metrics(samples, confidence_threshold, match_iou)
    raw_mask_ap = average_precision_metrics(samples, "mask_iou_raw", thresholds)
    ignore_mask_ap = average_precision_metrics(samples, "mask_iou_ignore", thresholds)
    box_ap = average_precision_metrics(samples, "box_iou", thresholds)
    return {
        "target_count": len(samples),
        "damage_and_ignore_aware_segmentation": threshold,
        "box_detection": {
            **detection_precision_recall(samples, confidence_threshold, "box_iou", match_iou),
            "map50": box_ap["map50"],
            "map50_95": box_ap["map50_95"],
            "per_class_ap": box_ap["per_class"],
        },
        "standard_mask_detection": {
            **detection_precision_recall(samples, confidence_threshold, "mask_iou_raw", match_iou),
            "map50": raw_mask_ap["map50"],
            "map50_95": raw_mask_ap["map50_95"],
            "per_class_ap": raw_mask_ap["per_class"],
        },
        "ignore_aware_mask_detection": {
            **detection_precision_recall(samples, confidence_threshold, "mask_iou_ignore", match_iou),
            "map50": ignore_mask_ap["map50"],
            "map50_95": ignore_mask_ap["map50_95"],
            "per_class_ap": ignore_mask_ap["per_class"],
        },
    }


def create_training_curves(
    results: list[dict[str, float]], output_path: Path, experiment_id: str = "Y8-UAV-B00"
) -> None:
    epochs = list(range(1, len(results) + 1))
    components = ("box", "seg", "cls", "dfl", "component_sum")
    titles = {
        "box": "Box loss",
        "seg": "Segmentation loss",
        "cls": "Classification loss",
        "dfl": "Distribution focal loss",
        "component_sum": "Sum of reported components",
    }
    figure, axes = plt.subplots(3, 2, figsize=(12, 12))
    for axis, component in zip(axes.flat, components, strict=False):
        key = f"{component}_loss"
        axis.plot(epochs, [row[f"train/{key}"] for row in results], label="Train", linewidth=2)
        axis.plot(epochs, [row[f"val/{key}"] for row in results], label="Validation", linewidth=2)
        axis.set_title(titles[component])
        axis.set_xlabel("Epoch")
        axis.set_ylabel("Loss")
        axis.grid(alpha=0.25)
        axis.legend()
    axes.flat[-1].axis("off")
    figure.suptitle(
        f"{experiment_id} training and validation losses", fontsize=15
    )
    figure.tight_layout(rect=(0, 0, 1, 0.97))
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def create_confusion_figure(
    metrics: dict[str, Any], output_path: Path, experiment_id: str = "Y8-UAV-B00"
) -> None:
    matrix = np.asarray(metrics["confusion_matrix"], dtype=np.int64)
    figure, axis = plt.subplots(figsize=(8.5, 6.5))
    image = axis.imshow(matrix, cmap="Blues")
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(column, row, str(matrix[row, column]), ha="center", va="center", color="black")
    axis.set_xticks(range(matrix.shape[1]), metrics["confusion_matrix_columns"], rotation=30, ha="right")
    axis.set_yticks(range(matrix.shape[0]), list(CLASS_NAMES.values()))
    axis.set_xlabel("Predicted outcome")
    axis.set_ylabel("True damage class")
    axis.set_title(
        f"{experiment_id} selected checkpoint — validation confusion matrix"
    )
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def sanitized_summary(full: dict[str, Any]) -> dict[str, Any]:
    pooled = full["metrics"]["pooled"]
    damage = pooled["damage_and_ignore_aware_segmentation"]
    selected_checkpoint = full["selected_checkpoint"]
    summary = {
        "experiment_id": full["experiment_id"],
        "run_id": full["run_id"],
        "phase": full.get("phase", 9),
        "status": full["status"],
        "protocol_id": full["protocol_id"],
        "dataset_id": full["dataset_id"],
        "claim_boundary": full["claim_boundary"],
        "selected_checkpoint": {
            "epoch": selected_checkpoint["epoch"],
            "confidence_threshold": selected_checkpoint["confidence_threshold"],
            "checkpoint_filename": Path(selected_checkpoint["path"]).name,
            "sha256": selected_checkpoint["sha256"],
            "ultralytics_best_pt_used_for_selection": selected_checkpoint[
                "ultralytics_best_pt_used_for_selection"
            ],
        },
        "selection_rule": full["selection_rule"],
        "training": full["training"],
        "pooled_metrics": {
            "macro_f1": damage["macro_f1"],
            "weighted_f1": damage["weighted_f1"],
            "balanced_accuracy": damage["balanced_accuracy"],
            "combined_major_destroyed_recall": damage["combined_major_destroyed_recall"],
            "building_coverage": damage["building_coverage"],
            "missed_building_rate": damage["missed_building_rate"],
            "dangerous_false_negative_count": damage["dangerous_false_negative_count"],
            "ignore_aware_mean_iou": damage["ignore_aware_mean_iou"],
            "ignore_aware_foreground_mean_iou": damage["ignore_aware_foreground_mean_iou"],
            "ignore_aware_dice": damage["ignore_aware_dice"],
            "box_precision": pooled["box_detection"]["precision"],
            "box_recall": pooled["box_detection"]["recall"],
            "box_map50": pooled["box_detection"]["map50"],
            "box_map50_95": pooled["box_detection"]["map50_95"],
            "mask_precision": pooled["standard_mask_detection"]["precision"],
            "mask_recall": pooled["standard_mask_detection"]["recall"],
            "mask_map50": pooled["standard_mask_detection"]["map50"],
            "mask_map50_95": pooled["standard_mask_detection"]["map50_95"],
            "ignore_aware_mask_map50": pooled["ignore_aware_mask_detection"]["map50"],
            "ignore_aware_mask_map50_95": pooled["ignore_aware_mask_detection"]["map50_95"],
            "class_metrics": damage["class_metrics"],
            "confusion_matrix": damage["confusion_matrix"],
            "confusion_matrix_columns": damage["confusion_matrix_columns"],
        },
        "metrics_by_source": {
            key: {
                "target_count": value["target_count"],
                "macro_f1": value["damage_and_ignore_aware_segmentation"]["macro_f1"],
                "combined_major_destroyed_recall": value["damage_and_ignore_aware_segmentation"][
                    "combined_major_destroyed_recall"
                ],
                "building_coverage": value["damage_and_ignore_aware_segmentation"]["building_coverage"],
                "ignore_aware_mask_map50_95": value["ignore_aware_mask_detection"]["map50_95"],
            }
            for key, value in full["metrics"]["by_source"].items()
        },
        "metrics_by_event": {
            key: {
                "target_count": value["target_count"],
                "macro_f1": value["damage_and_ignore_aware_segmentation"]["macro_f1"],
                "combined_major_destroyed_recall": value["damage_and_ignore_aware_segmentation"][
                    "combined_major_destroyed_recall"
                ],
                "building_coverage": value["damage_and_ignore_aware_segmentation"]["building_coverage"],
                "ignore_aware_mask_map50_95": value["ignore_aware_mask_detection"]["map50_95"],
            }
            for key, value in full["metrics"]["by_event"].items()
        },
        "calibration": full["calibration"],
        "ultralytics_selected_epoch_metrics": full["ultralytics_selected_epoch_metrics"],
        "checks": full["checks"],
        "limitations": full["limitations"],
    }
    if "phase10_screen" in full:
        summary["phase10_screen"] = full["phase10_screen"]
    if "phase11_screen" in full:
        summary["phase11_screen"] = full["phase11_screen"]
    return summary


def _load_validation_images(all_rows, config, output_root):
    """Resolve validation images and write the list used for checkpoint evaluation."""
    validation_rows = sorted(
        (row for row in all_rows if row["future_split"] == "VALIDATION"),
        key=lambda row: row["sample_id"],
    )
    phase7_root = project_path(config["materialized_manifest"]).parent
    validation_image_list = output_root / "validation_images.txt"
    validation_image_paths = [
        str(evaluation_image_path(row, config, phase7_root).resolve())
        for row in validation_rows
    ]
    validation_image_list.write_text(
        "\n".join(validation_image_paths) + "\n", encoding="utf-8"
    )
    return validation_image_list, validation_rows


def _evaluate_checkpoints(
    run_dir, config, prediction_root, validation_rows, target_root, validation_image_list,
    evaluation, match_iou,
):
    """Evaluate candidate epochs on validation images and apply the configured selection rule."""
    selection_rows: list[dict[str, Any]] = []
    epoch_ap_rows: list[dict[str, Any]] = []
    cached_prediction_count = 0
    evaluation_started = time.perf_counter()
    for epoch, checkpoint in enumerate(expected_checkpoints(run_dir, config["training"]["epochs"]), start=1):
        prediction_path = prediction_root / f"epoch{epoch:02d}.jsonl.gz"
        cached_prediction_count += int(prediction_path.is_file())
        samples = infer_checkpoint(
            checkpoint,
            validation_rows,
            config,
            prediction_path,
            target_root,
            validation_image_list,
        )
        ignore_ap = average_precision_metrics(
            samples, "mask_iou_ignore", evaluation["ap_iou_thresholds"]
        )
        raw_mask_ap = average_precision_metrics(
            samples, "mask_iou_raw", evaluation["ap_iou_thresholds"]
        )
        box_ap = average_precision_metrics(samples, "box_iou", evaluation["ap_iou_thresholds"])
        epoch_ap_rows.append(
            {
                "epoch": epoch,
                "box_map50": box_ap["map50"],
                "box_map50_95": box_ap["map50_95"],
                "mask_map50": raw_mask_ap["map50"],
                "mask_map50_95": raw_mask_ap["map50_95"],
                "ignore_aware_mask_map50": ignore_ap["map50"],
                "ignore_aware_mask_map50_95": ignore_ap["map50_95"],
            }
        )
        for threshold in evaluation["confidence_thresholds"]:
            selection_rows.append(selection_row(epoch, threshold, samples, ignore_ap, match_iou))
        logger.info(f"PASS evaluated epoch {epoch:02d}/30", extra={"flush": True})

    selected, selection_rule = select_authoritative_candidate(
        selection_rows, evaluation["similar_primary_band"]
    )
    selected_epoch = int(selected["epoch"])
    selected_threshold = float(selected["confidence_threshold"])
    selected_prediction_path = prediction_root / f"epoch{selected_epoch:02d}.jsonl.gz"
    return (
        cached_prediction_count, epoch_ap_rows, evaluation_started,
        selected, selected_epoch, selected_prediction_path,
        selected_threshold, selection_rows, selection_rule,
    )


def _export_evaluation_metrics(
    output_root, selection_rows, epoch_ap_rows, samples, dangerous_rows, damage_metrics,
    results, config,
):
    """Save selection, error and confusion tables alongside the evaluation plots."""
    local_selection_path = output_root / "checkpoint_threshold_selection.csv"
    local_ap_path = output_root / "epoch_ap_metrics.csv"
    write_csv(local_selection_path, selection_rows)
    write_csv(local_ap_path, epoch_ap_rows)
    write_csv(output_root / "selected_epoch_predictions.csv", flatten_prediction_rows(samples))
    dangerous_fields = [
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
    ]
    write_csv(output_root / "dangerous_false_negatives.csv", dangerous_rows, dangerous_fields)
    confusion_rows = [
        {"true_label": CLASS_NAMES[index], **dict(zip(damage_metrics["confusion_matrix_columns"], row, strict=True))}
        for index, row in enumerate(damage_metrics["confusion_matrix"])
    ]
    write_csv(output_root / "confusion_matrix.csv", confusion_rows)
    create_training_curves(
        results,
        output_root / "training_validation_loss_curves.png",
        config["experiment_id"],
    )
    create_confusion_figure(
        damage_metrics,
        output_root / "selected_confusion_matrix.png",
        config["experiment_id"],
    )
    return (
        confusion_rows, local_ap_path, local_selection_path,
    )


def _describe_augmentation(run_dir, selected_epoch, results, config, training):
    """Extract the selected checkpoint and the evidence for its training augmentation settings."""
    selected_checkpoint = run_dir / "weights" / f"epoch{selected_epoch - 1}.pt"
    selected_ultralytics = results[selected_epoch - 1]
    phase11_profile = augmentation_profile(config)
    augmentation_label = (
        "none" if phase11_profile is None else phase11_profile["family"]
    )
    profile_scope = (
        None if phase11_profile is None else phase11_profile.get("application_scope", "train_only")
    )
    augmentation_checks = (
        {"zero_augmentation": training["zero_augmentation"]}
        if phase11_profile is None
        else {
            "registered_phase11_preprocessing_used": (
                training["registered_augmentation_profile"] == phase11_profile
                and not training["zero_augmentation"]
            ),
            "phase11_preprocessing_train_and_validation": (
                profile_scope == "train_and_validation"
                and phase11_profile["train_only"] is False
                and phase11_profile["validation_preprocessing"]
                in {"same deterministic transform", "same_deterministic_transform"}
                and config.get("evaluation_image_root") is not None
            ),
        }
        if profile_scope == "train_and_validation"
        else {
            "registered_phase11_augmentation_used": (
                training["registered_augmentation_profile"] == phase11_profile
                and not training["zero_augmentation"]
            ),
            "phase11_augmentation_train_only": (
                phase11_profile["train_only"] is True
                and phase11_profile["validation_augmentation"] == "none"
            ),
        }
    )
    return (
        augmentation_checks, augmentation_label, phase11_profile,
        selected_checkpoint, selected_ultralytics,
    )


def _write_evaluation_report(
    config, full_summary, selection_rows, epoch_ap_rows, confusion_rows, dangerous_rows,
    selected_epoch, selected_threshold,
):
    """Write the selected checkpoint's metrics and severe error summaries to the report directory."""
    report_root = project_path(config["sanitized_report_root"])
    report_root.mkdir(parents=True, exist_ok=True)
    write_json(report_root / "summary.json", sanitized_summary(full_summary))
    write_csv(report_root / "checkpoint_threshold_selection.csv", selection_rows)
    write_csv(report_root / "epoch_ap_metrics.csv", epoch_ap_rows)
    write_csv(report_root / "confusion_matrix.csv", confusion_rows)
    dangerous_summary_counter = Counter(
        (row["true_label"], row["outcome"], row["source_file"], row["event"])
        for row in dangerous_rows
    )
    dangerous_summary_rows = [
        {
            "true_label": key[0],
            "outcome": key[1],
            "source_file": key[2],
            "event": key[3],
            "count": count,
        }
        for key, count in sorted(dangerous_summary_counter.items())
    ]
    write_csv(
        report_root / "dangerous_false_negative_summary.csv",
        dangerous_summary_rows,
        ["true_label", "outcome", "source_file", "event", "count"],
    )
    logger.info(
        f"PASS phase-{config['phase']} evaluation for {config['experiment_id']}: "
        f"selected epoch {selected_epoch}, threshold {selected_threshold:.2f}",
        extra={"flush": True},
    )


def _evaluation_limitations(config):
    """Return the interpretation limits for this phase of the detector study."""
    return [
        "Validation is within the five known sources; different buildings from the same orthomosaic "
        "deliberately occur in train and validation.",
        "Centered one-building crops do not demonstrate free detection over a complete orthomosaic.",
        f"Hurricane Laura remained sealed and was not read; definitive cross-hurricane generalization is "
        f"not evaluated in phase {config['phase']}.",
        "Hurricane Idalia has one destroyed validation building and no destroyed training building, "
        "so its destroyed-class estimate is unstable.",
        "Checkpoint and threshold selection use development validation, so the selected validation "
        "metrics are optimistic and not a final unbiased estimate.",
        "The calibration result is a detection-confidence diagnostic, not full four-class probability calibration.",
        "The reported component-sum curves are sums of Ultralytics' four reported loss components, "
        "not a separately optimized loss scalar.",
        "Evaluation target masks use the exact Pillow 9.0.1 polygon rasterizer from phase 7 because "
        "Pillow 12.3.0 changes 18 polygon boundaries by one to four pixels.",
    ]


def run_evaluation(
    config: dict[str, Any],
    output_root: Path,
    all_rows: list[dict[str, str]],
    input_audit: dict[str, Any],
    training: dict[str, Any],
) -> dict[str, Any]:
    validation_image_list, validation_rows = _load_validation_images(all_rows, config, output_root)
    run_dir = Path(training["run_directory"])
    results = normalized_results(Path(training["results_csv"]), config["training"]["epochs"])
    evaluation = config["evaluation"]
    match_iou = evaluation["instance_match_mask_iou"]
    prediction_root = output_root / "predictions"
    target_root, target_rasterization = prepare_evaluation_targets(config, output_root)
    (
        cached_prediction_count, epoch_ap_rows, evaluation_started,
        selected, selected_epoch, selected_prediction_path,
        selected_threshold, selection_rows, selection_rule,
    ) = _evaluate_checkpoints(
        run_dir, config, prediction_root, validation_rows, target_root,
        validation_image_list, evaluation, match_iou,
    )
    samples = read_prediction_records(selected_prediction_path, len(validation_rows))
    pooled = detailed_slice(samples, selected_threshold, config)
    by_source = {
        source: detailed_slice(filtered_samples(samples, "source_file", source), selected_threshold, config)
        for source in sorted({sample["source_file"] for sample in samples})
    }
    by_event = {
        event: detailed_slice(filtered_samples(samples, "event", event), selected_threshold, config)
        for event in sorted({sample["event"] for sample in samples})
    }
    damage_metrics = pooled["damage_and_ignore_aware_segmentation"]
    calibration = detection_calibration(samples, selected_threshold, "mask_iou_ignore", match_iou)
    dangerous_rows = damage_metrics.pop("dangerous_false_negatives")
    (
        confusion_rows, local_ap_path, local_selection_path,
    ) = _export_evaluation_metrics(
        output_root, selection_rows, epoch_ap_rows, samples, dangerous_rows, damage_metrics,
        results, config,
    )

    (
        augmentation_checks, augmentation_label, phase11_profile,
        selected_checkpoint, selected_ultralytics,
    ) = _describe_augmentation(run_dir, selected_epoch, results, config, training)
    full_summary = {
        "experiment_id": config["experiment_id"],
        "run_id": config["run_id"],
        "phase": config["phase"],
        "status": "COMPLETE",
        "protocol_id": config["protocol_id"],
        "dataset_id": config["dataset_id"],
        "claim_boundary": (
            "Within-source validation on five known UAS sources; not evidence of unseen-source, "
            "unseen-hurricane, or full-orthomosaic free detection."
        ),
        "input_audit": input_audit,
        "target_rasterization": target_rasterization,
        "training": {
            "epochs": training["epochs_completed"],
            "seed": config["training"]["seed"],
            "device": "cpu",
            "amp": False,
            "augmentation": augmentation_label,
            "augmentation_profile": phase11_profile,
            "wall_minutes": training["timing"]["total_wall_minutes"],
            "optimizer": training["optimizer"],
            "epoch_checkpoint_count": training["epoch_checkpoint_count"],
        },
        "selected_checkpoint": {
            "epoch": selected_epoch,
            "confidence_threshold": selected_threshold,
            "path": str(selected_checkpoint),
            "sha256": sha256_file(selected_checkpoint),
            "prediction_record": str(selected_prediction_path),
            "ultralytics_best_pt_used_for_selection": False,
        },
        "selection_rule": selection_rule,
        "selection_row": selected,
        "metrics": {
            "pooled": pooled,
            "by_source": by_source,
            "by_event": by_event,
            "by_damage_class": damage_metrics["class_metrics"],
            "imagery_modality": {"UAS": pooled},
        },
        "calibration": calibration,
        "ultralytics_selected_epoch_metrics": selected_ultralytics,
        "timing": {
            **training["timing"],
            "checkpoint_grid_evaluation_seconds": time.perf_counter() - evaluation_started,
            "checkpoint_prediction_records_reused": cached_prediction_count,
            "checkpoint_grid_evaluation_mode": (
                "fresh_inference" if cached_prediction_count == 0 else "cached_prediction_records"
            ),
        },
        "artifacts": {
            "training_results": training["results_csv"],
            "resolved_training_args": str(run_dir / "args.yaml"),
            "checkpoint_threshold_selection": str(local_selection_path),
            "epoch_ap_metrics": str(local_ap_path),
            "selected_epoch_predictions": str(output_root / "selected_epoch_predictions.csv"),
            "dangerous_false_negatives": str(output_root / "dangerous_false_negatives.csv"),
            "confusion_matrix": str(output_root / "confusion_matrix.csv"),
            "loss_curves": str(output_root / "training_validation_loss_curves.png"),
            "confusion_figure": str(output_root / "selected_confusion_matrix.png"),
        },
        "checks": {
            "full_frozen_manifest_used": True,
            "all_30_epochs_completed": training["epochs_completed"] == 30,
            "all_30_epoch_checkpoints_present": training["epoch_checkpoint_count"] == 30,
            "all_30_epochs_evaluated": len(epoch_ap_rows) == 30,
            "all_570_epoch_threshold_pairs_evaluated": len(selection_rows) == 570,
            **augmentation_checks,
            "approved_cpu_backend_used": True,
            "automatic_mixed_precision_disabled": True,
            "alpha_validity_adapter_used": training["alpha_validity_loss_adapter"] == "MaskedV8SegmentationLoss",
            "all_evaluation_targets_match_phase7_exactly": target_rasterization["exact_manifest_pixel_counts"],
            "zero_final_event_references": input_audit["final_event_audit"]["sealed_references"] == 0,
            "zero_final_event_source_reads": input_audit["source_data_reads_from_final_event"] == 0,
            "authoritative_checkpoint_selected_by_registered_rule": True,
            "pooled_source_event_and_class_metrics_present": bool(
                by_source and by_event and damage_metrics["class_metrics"]
            ),
            "dangerous_false_negatives_audited": len(dangerous_rows)
            == damage_metrics["dangerous_false_negative_count"],
            "training_and_validation_loss_curves_present": (
                output_root / "training_validation_loss_curves.png"
            ).is_file(),
        },
        "limitations": _evaluation_limitations(config),
    }
    if "phase11_screen" in config:
        full_summary["phase11_screen"] = config["phase11_screen"]
    require(all(full_summary["checks"].values()), "At least one phase-9 exit check failed")
    write_json(output_root / "summary.json", full_summary)

    _write_evaluation_report(
        config, full_summary, selection_rows, epoch_ap_rows, confusion_rows, dangerous_rows,
        selected_epoch, selected_threshold,
    )
    return full_summary


def run(config_path: Path = DEFAULT_CONFIG, stage: str = "all") -> dict[str, Any]:
    config = load_config(config_path)
    output_root = project_path(config["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    rows, input_audit = validate_inputs(config)
    write_json(output_root / "input_audit.json", input_audit)
    write_json(output_root / "resolved_phase9_config.json", config)
    environment = environment_record(config)
    validate_environment(config, environment)
    write_json(output_root / "environment.json", environment)
    if stage == "validate":
        return {"status": "PASS", "input_audit": input_audit, "environment": environment}
    training = run_training(config, output_root, input_audit)
    if stage == "train":
        return training
    return run_evaluation(config, output_root, rows, input_audit, training)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--stage",
        choices=("validate", "train", "evaluate", "all"),
        default="all",
        help="Run fail-closed validation only, training only, evaluation after training, or both.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stage = "all" if args.stage == "evaluate" else args.stage
    if args.stage == "evaluate":
        config = load_config(args.config)
        output_root = project_path(config["output_root"])
        require((output_root / "training_complete.json").is_file(), "Evaluation requires completed training")
    summary = run(args.config, stage=stage)
    logger.info(json.dumps({"status": summary["status"]}, sort_keys=True))


if __name__ == "__main__":
    main()
