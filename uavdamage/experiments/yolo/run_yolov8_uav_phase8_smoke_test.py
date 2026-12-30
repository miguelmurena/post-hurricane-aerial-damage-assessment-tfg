#!/usr/bin/env python3
"""Run the deterministic one-epoch YOLOv8 UAV phase-8 technical test."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import platform
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import psutil
import torch
import yaml
from ultralytics import YOLO, __version__ as ultralytics_version, settings

from uavdamage._logging import get_logger
from uavdamage import _platform
from uavdamage.validity.yolov8_uav_validity import ValiditySegmentationTrainer

logger = get_logger(__name__)


DEFAULT_CONFIG = Path("configs/yolov8_uav_phase8_smoke_test.json")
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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    require(config["phase"] == 8, "Unexpected phase")
    require(config["protocol_id"] == "Y8-UAV-PROTOCOL-v1", "Unexpected protocol")
    require(config["dataset_id"] == "Y8-UAV-DATASET-v1", "Unexpected dataset")
    require(config["subset"]["technical_only"] is True, "Smoke metrics must be technical-only")
    require(config["training"]["epochs"] == 1, "Phase 8 must run exactly one epoch")
    require(config["training"]["imgsz"] == 96, "Unexpected input size")
    require(config["training"]["batch"] == 16, "Unexpected batch size")
    require(config["training"]["seed"] == 17, "Unexpected seed")
    require(config["training"]["patience"] == 0, "Early stopping must be disabled")
    for name, value in config["training"]["augmentation"].items():
        require(value == 0.0, f"Augmentation is not disabled: {name}={value}")
    return config


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def deterministic_key(row: dict[str, str], salt: str) -> str:
    return hashlib.sha256(f"{salt}|{row['sample_id']}".encode()).hexdigest()


def select_subset(rows: list[dict[str, str]], config: dict[str, Any]) -> list[dict[str, str]]:
    subset = config["subset"]
    grouped: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        require(row["augmentation_applied"] == "False", "Augmented row found in phase-7 dataset")
        require(row["dark_rgb_validity_used"] == "False", "Dark-RGB validity heuristic found")
        grouped[(row["future_split"], row["source_file"], row["label"])].append(row)

    selected: list[dict[str, str]] = []
    for key in sorted(grouped):
        role = key[0]
        limit = (
            subset["train_per_nonempty_source_class_cell"]
            if role == "TRAIN"
            else subset["validation_per_source_class_cell"]
        )
        candidates = sorted(
            grouped[key], key=lambda row: (deterministic_key(row, subset["selection_salt"]), row["sample_id"])
        )
        if role == "TRAIN":
            require(len(candidates) >= limit, f"Not enough rows for smoke-test cell {key}")
        else:
            require(candidates, f"Empty validation smoke-test cell {key}")
        selected.extend(candidates[: min(limit, len(candidates))])

    selected.sort(key=lambda row: (row["future_split"], row["source_file"], row["class_id"], row["sample_id"]))
    train = [row for row in selected if row["future_split"] == "TRAIN"]
    validation = [row for row in selected if row["future_split"] == "VALIDATION"]
    require(len(train) == subset["expected_train_samples"], "Unexpected smoke train count")
    require(len(validation) == subset["expected_validation_samples"], "Unexpected smoke validation count")
    require(
        len({(row["source_file"], row["label"]) for row in train}) == subset["expected_train_cells"],
        "Unexpected smoke train cell count",
    )
    require(
        len({(row["source_file"], row["label"]) for row in validation})
        == subset["expected_validation_cells"],
        "Unexpected smoke validation cell count",
    )

    for group_field in ("sample_id", "building_group_id", "split_group_id"):
        train_groups = {row[group_field] for row in train}
        validation_groups = {row[group_field] for row in validation}
        require(not train_groups & validation_groups, f"Smoke split leakage in {group_field}")
    require(
        all("laura" not in "|".join(row.values()).lower() for row in selected),
        "Sealed final-event reference found in smoke subset",
    )
    return selected


def write_subset_artifacts(
    rows: list[dict[str, str]], config: dict[str, Any], output_root: Path
) -> tuple[Path, Path]:
    subset_dir = output_root / "subset"
    subset_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = subset_dir / "subset_manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    phase7_root = Path(config["materialized_manifest"]).parent
    role_paths: dict[str, Path] = {}
    for role, filename in (("TRAIN", "train.txt"), ("VALIDATION", "val.txt")):
        path = subset_dir / filename
        image_paths = [
            str((phase7_root / row["image_path"]).resolve())
            for row in rows
            if row["future_split"] == role
        ]
        path.write_text("\n".join(image_paths) + "\n", encoding="utf-8")
        role_paths[role] = path.resolve()

    dataset_yaml = subset_dir / "dataset.yaml"
    dataset_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(Path(config["dataset_root"]).resolve()),
                "train": str(role_paths["TRAIN"]),
                "val": str(role_paths["VALIDATION"]),
                "names": {0: "no damage", 1: "minor damage", 2: "major damage", 3: "destroyed"},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return manifest_path, dataset_yaml


class RuntimeMonitor:
    """Collect train/validation durations and conservative process-memory peaks."""

    def __init__(self) -> None:
        self.train_started: float | None = None
        self.val_started: float | None = None
        self.train_seconds: list[float] = []
        self.validation_seconds: list[float] = []
        self.peak_rss_bytes = 0
        self.peak_mps_allocated_bytes = 0
        self.peak_mps_driver_bytes = 0

    def sample(self, _context: Any) -> None:
        self.peak_rss_bytes = max(self.peak_rss_bytes, psutil.Process().memory_info().rss)
        if torch.backends.mps.is_available():
            self.peak_mps_allocated_bytes = max(
                self.peak_mps_allocated_bytes, int(torch.mps.current_allocated_memory())
            )
            self.peak_mps_driver_bytes = max(
                self.peak_mps_driver_bytes, int(torch.mps.driver_allocated_memory())
            )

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


def read_last_metrics(results_csv: Path) -> tuple[list[dict[str, str]], dict[str, float]]:
    rows = read_csv(results_csv)
    require(len(rows) == 1, f"Expected exactly one results row, got {len(rows)}")
    normalized = {key.strip(): value for key, value in rows[0].items()}
    require(REQUIRED_LOSS_COLUMNS <= normalized.keys(), "Required train/validation losses are missing")
    return rows, {
        key: float(value)
        for key, value in normalized.items()
        if value not in {"", None}
    }


def create_loss_figure(metrics: dict[str, float], output_path: Path) -> None:
    components = ["box_loss", "seg_loss", "cls_loss", "dfl_loss"]
    train = [metrics[f"train/{name}"] for name in components]
    validation = [metrics[f"val/{name}"] for name in components]
    positions = list(range(len(components)))
    offset = 0.10
    figure, axis = plt.subplots(figsize=(9, 5))
    train_positions = [value - offset for value in positions]
    validation_positions = [value + offset for value in positions]
    axis.scatter(train_positions, train, s=85, marker="o", label="Train", zorder=3)
    axis.scatter(validation_positions, validation, s=85, marker="s", label="Validation", zorder=3)
    for x_value, loss in zip(train_positions, train):
        axis.annotate(f"{loss:.3f}", (x_value, loss), xytext=(0, 8), textcoords="offset points", ha="center")
    for x_value, loss in zip(validation_positions, validation):
        axis.annotate(f"{loss:.3f}", (x_value, loss), xytext=(0, -14), textcoords="offset points", ha="center")
    axis.set_xticks(positions, [name.replace("_", " ") for name in components])
    axis.set_ylabel("Loss after one technical epoch")
    axis.set_title("YOLOv8 UAV phase 8 — technical loss comparison")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def create_binary_log_loss_figure(output_path: Path) -> None:
    """Plot the BCE/log-loss function used for positive and negative binary targets."""
    epsilon = 1e-4
    point_count = 1000
    probabilities = [
        epsilon + index * (1.0 - 2.0 * epsilon) / (point_count - 1)
        for index in range(point_count)
    ]
    positive_target_loss = [-math.log(probability) for probability in probabilities]
    negative_target_loss = [-math.log(1.0 - probability) for probability in probabilities]

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    panels = (
        (axes[0], positive_target_loss, "True label = 1", "Log loss = −ln(p)", "#2563EB"),
        (axes[1], negative_target_loss, "True label = 0", "Log loss = −ln(1 − p)", "#D97706"),
    )
    for axis, losses, title, formula, color in panels:
        axis.plot(probabilities, losses, color=color, linewidth=2.2)
        axis.scatter([0.5], [math.log(2.0)], color=color, edgecolor="#111827", zorder=3)
        axis.annotate(
            "p = 0.5, loss = 0.693",
            (0.5, math.log(2.0)),
            xytext=(0, 12),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )
        axis.set_title(f"{title}\n{formula}")
        axis.set_xlabel("Predicted probability p")
        axis.set_xlim(-0.02, 1.02)
        axis.set_ylim(-0.2, 9.5)
        axis.grid(alpha=0.22)
    axes[0].set_ylabel("Binary log loss")
    figure.suptitle("Binary log loss as a function of predicted probability", fontsize=15)
    figure.text(
        0.5,
        0.01,
        "Explanatory function used for binary class and mask decisions; not phase-8 model results.",
        ha="center",
        fontsize=9,
        color="#4B5563",
    )
    figure.tight_layout(rect=(0, 0.05, 1, 0.92))
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def environment_record(config: dict[str, Any], weights: Path) -> dict[str, Any]:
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
        "mps_built": torch.backends.mps.is_built(),
        "mps_available": torch.backends.mps.is_available(),
        "weights_path": str(weights),
        "weights_size_bytes": weights.stat().st_size,
        "weights_sha256": sha256_file(weights),
        "dependency_lock_sha256": sha256_file(Path(config["environment"]["lock_file"])),
    }


def validate_environment(config: dict[str, Any], record: dict[str, Any]) -> None:
    for name in ("python", "ultralytics", "torch", "torchvision"):
        require(record[name] == config["environment"][name], f"Unexpected {name}: {record[name]}")
    requested_device = config["environment"]["device"]
    require(requested_device in {"mps", "cpu"}, f"Unsupported phase-8 device: {requested_device}")
    if requested_device == "mps":
        require(record["mps_available"] is True, "MPS is not available to the training process")
    require(record["weights_size_bytes"] == config["weights"]["size_bytes"], "Wrong weight size")
    require(record["weights_sha256"] == config["weights"]["sha256"], "Wrong weight digest")


def projected_runtime(
    monitor: RuntimeMonitor, config: dict[str, Any]
) -> dict[str, float | int]:
    require(monitor.train_seconds, "Training duration was not captured")
    require(monitor.validation_seconds, "Validation duration was not captured")
    batch = config["training"]["batch"]
    smoke_train_batches = math.ceil(config["subset"]["expected_train_samples"] / batch)
    smoke_val_batches = math.ceil(config["subset"]["expected_validation_samples"] / batch)
    full_train_batches = math.ceil(config["full_dataset_counts"]["train"] / batch)
    full_val_batches = math.ceil(config["full_dataset_counts"]["validation"] / batch)
    train_seconds = monitor.train_seconds[0]
    validation_seconds = monitor.validation_seconds[0]
    projected_epoch_seconds = (
        train_seconds * full_train_batches / smoke_train_batches
        + validation_seconds * full_val_batches / smoke_val_batches
    )
    projected_30_epoch_minutes = projected_epoch_seconds * 30 / 60
    return {
        "smoke_train_batches": smoke_train_batches,
        "smoke_validation_batches": smoke_val_batches,
        "full_train_batches": full_train_batches,
        "full_validation_batches": full_val_batches,
        "observed_train_seconds": train_seconds,
        "observed_first_validation_seconds": validation_seconds,
        "validation_passes_observed": len(monitor.validation_seconds),
        "projected_full_epoch_seconds": projected_epoch_seconds,
        "projected_30_epoch_minutes": projected_30_epoch_minutes,
    }


def training_arguments(config: dict[str, Any], dataset_yaml: Path, output_root: Path) -> dict[str, Any]:
    fixed = config["training"]
    args = {
        "data": str(dataset_yaml.resolve()),
        "epochs": fixed["epochs"],
        "imgsz": fixed["imgsz"],
        "batch": fixed["batch"],
        "device": config["environment"]["device"],
        "workers": fixed["workers"],
        "project": str((output_root / "runs").resolve()),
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
    args.update(fixed["augmentation"])
    return args


def _train_smoke_model(weights, config, dataset_yaml, output_root):
    """Run the short training check and return the model, monitor and elapsed time."""
    settings.update({"sync": False})
    monitor = RuntimeMonitor()
    model = YOLO(str(weights))
    require(model.task == "segment", f"Unexpected model task: {model.task}")
    model.add_callback("on_train_epoch_start", monitor.on_train_epoch_start)
    model.add_callback("on_train_batch_end", monitor.on_train_batch_end)
    model.add_callback("on_train_epoch_end", monitor.on_train_epoch_end)
    model.add_callback("on_val_start", monitor.on_val_start)
    model.add_callback("on_val_batch_end", monitor.on_val_batch_end)
    model.add_callback("on_val_end", monitor.on_val_end)

    args = training_arguments(config, dataset_yaml, output_root)
    wall_started = time.perf_counter()
    model.train(trainer=ValiditySegmentationTrainer, **args)
    wall_seconds = time.perf_counter() - wall_started
    return model, monitor, wall_seconds


def _describe_determinism(is_mps):
    """Record which reproducibility checks are available on the selected device."""
    determinism_record = (
        {
            "backend": "mps",
            "requested": True,
            "bitwise_repeatability_status": "NOT GUARANTEED",
            "unsupported_operations_observed": [
                "index_put_with_accumulate_mps",
                "scatter_reduce_mps",
            ],
            "consequence": (
                "MPS is best-effort deterministic; strict paired reproducibility requires a controlled "
                "CPU check or another deterministic backend before scientific comparisons."
            ),
        }
        if is_mps
        else {
            "backend": "cpu",
            "requested": True,
            "bitwise_repeatability_status": "PENDING PAIRED COMPARISON",
            "unsupported_operations_observed": [],
            "consequence": (
                "This run must be compared with an identical isolated CPU repeat before determinism can "
                "be accepted."
            ),
        }
    )
    return determinism_record


def run(config_path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = load_config(config_path)
    output_root = Path(config["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    run_dir = output_root / "runs" / config["training"]["run_name"]
    require(not run_dir.exists(), f"Refusing to overwrite existing run: {run_dir}")

    dataset_summary = json.loads(Path(config["dataset_summary"]).read_text(encoding="utf-8"))
    require(
        dataset_summary["core_dataset_fingerprint_sha256"] == config["expected_dataset_sha256"],
        "Phase-7 dataset fingerprint changed",
    )
    require(
        dataset_summary["effective_assignment_fingerprint_sha256"]
        == config["expected_effective_assignment_sha256"],
        "Phase-7 assignment fingerprint changed",
    )
    require(all(dataset_summary["checks"].values()), "A phase-7 dataset check is no longer passing")

    rows = read_csv(Path(config["materialized_manifest"]))
    selected = select_subset(rows, config)
    subset_manifest, dataset_yaml = write_subset_artifacts(selected, config, output_root)

    weights = Path(config["weights"]["local_path"])
    record = environment_record(config, weights)
    validate_environment(config, record)
    (output_root / "environment.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    model, monitor, wall_seconds = _train_smoke_model(weights, config, dataset_yaml, output_root)

    trainer = model.trainer
    actual_run_dir = Path(trainer.save_dir)
    require(actual_run_dir.resolve() == run_dir.resolve(), "Unexpected Ultralytics output directory")
    results_csv = actual_run_dir / "results.csv"
    require(results_csv.is_file(), "Missing results.csv")
    _, metrics = read_last_metrics(results_csv)
    checkpoints = [actual_run_dir / "weights" / name for name in ("last.pt", "best.pt")]
    require(all(path.is_file() for path in checkpoints), "Required checkpoint is missing")
    require((actual_run_dir / "args.yaml").is_file(), "Resolved args.yaml is missing")

    figure_path = output_root / "phase8_loss_comparison.png"
    log_loss_function_figure_path = output_root / "phase8_binary_log_loss_function.png"
    create_loss_figure(metrics, figure_path)
    create_binary_log_loss_figure(log_loss_function_figure_path)
    timing = projected_runtime(monitor, config)
    target_minutes = config["runtime_guardrails_minutes"]["target"]
    threshold_minutes = config["runtime_guardrails_minutes"]["stop_above"]
    runtime_within_limit = timing["projected_30_epoch_minutes"] <= threshold_minutes
    runtime_within_target = timing["projected_30_epoch_minutes"] <= target_minutes
    decision = "PASS" if runtime_within_target else "NEEDS DECISION — RUNTIME APPROVAL"
    actual_device = str(trainer.device)
    requested_device = config["environment"]["device"]
    is_mps = actual_device == "mps"
    determinism_record = _describe_determinism(is_mps)
    summary = {
        "experiment_id": config["experiment_id"],
        "phase": 8,
        "status": decision,
        "technical_only": True,
        "performance_interpretation_prohibited": True,
        "dataset_id": config["dataset_id"],
        "dataset_fingerprint_sha256": config["expected_dataset_sha256"],
        "effective_assignment_sha256": config["expected_effective_assignment_sha256"],
        "subset": {
            "train": config["subset"]["expected_train_samples"],
            "validation": config["subset"]["expected_validation_samples"],
            "manifest": str(subset_manifest),
            "manifest_sha256": sha256_file(subset_manifest),
            "dataset_yaml": str(dataset_yaml),
            "dataset_yaml_sha256": sha256_file(dataset_yaml),
            "zero_cross_role_sample_building_and_split_groups": True,
            "zero_final_event_references": True,
            "zero_augmentation": True,
        },
        "environment": record,
        "resolved_training_arguments": serializable(vars(trainer.args)),
        "optimizer": type(trainer.optimizer).__name__,
        "loss_adapter": {
            "class": "MaskedV8SegmentationLoss",
            "invalid_pixel_weight": 0.0,
            "box_and_class_losses_active": True,
        },
        "determinism": determinism_record,
        "metrics": metrics,
        "timing": {**timing, "total_wall_seconds_including_setup_and_final_validation": wall_seconds},
        "memory": {
            "peak_process_rss_bytes_sampled": monitor.peak_rss_bytes,
            "peak_process_rss_bytes_resource": _platform.peak_rss_native(),
            "peak_mps_allocated_bytes_sampled": monitor.peak_mps_allocated_bytes,
            "peak_mps_driver_bytes_sampled": monitor.peak_mps_driver_bytes,
        },
        "artifacts": {
            "run_directory": str(actual_run_dir),
            "results_csv": str(results_csv),
            "resolved_args": str(actual_run_dir / "args.yaml"),
            "last_checkpoint": str(checkpoints[0]),
            "best_checkpoint": str(checkpoints[1]),
            "loss_figure": str(figure_path),
            "loss_figure_y_scale": "linear",
            "binary_log_loss_function_figure": str(log_loss_function_figure_path),
        },
        "checks": {
            "data_loaded": True,
            "one_epoch_completed": True,
            "train_losses_present": True,
            "validation_losses_present": True,
            "metrics_present": any(key.startswith("metrics/") for key in metrics),
            "checkpoints_present": True,
            "figure_present": figure_path.is_file(),
            "binary_log_loss_function_figure_present": log_loss_function_figure_path.is_file(),
            "requested_device_used": actual_device == requested_device,
            "projected_runtime_within_one_hour_target": runtime_within_target,
            "projected_runtime_within_four_hours": runtime_within_limit,
        },
        "limitations": [
            "The subset and single epoch test only technical integration; its model metrics are not "
            "scientific results.",
            "The 30-epoch projection scales one observed small-subset epoch by batch counts and remains approximate.",
            "Standard Ultralytics mask metrics do not yet apply the project validity mask; ignore-aware "
            "metrics remain required before model selection.",
        ],
    }
    technical_checks = {
        key: value
        for key, value in summary["checks"].items()
        if key not in {
            "projected_runtime_within_one_hour_target",
            "projected_runtime_within_four_hours",
        }
    }
    require(all(technical_checks.values()), "At least one technical phase-8 exit check failed")
    summary_path = output_root / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    logger.info(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
