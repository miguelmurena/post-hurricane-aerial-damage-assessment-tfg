#!/usr/bin/env python3
"""Measure phase-10 resolution cost without using one-epoch metrics for selection."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Mapping

import psutil
from ultralytics import YOLO, settings

from uavdamage._logging import get_logger
from uavdamage import _platform
from uavdamage._paths import ROOT
from uavdamage.experiments.yolo.run_yolov8_uav_phase9_baseline import (
    RuntimeMonitor,
    environment_record,
    project_path,
    serializable,
    sha256_file,
    validate_environment,
)
from uavdamage.validity.yolov8_uav_validity import ValiditySegmentationTrainer

logger = get_logger(__name__)


DEFAULT_CONFIG = ROOT / "configs/yolov8_uav_phase10.json"
ZERO_AUGMENTATION = {
    "hsv_h": 0.0,
    "hsv_s": 0.0,
    "hsv_v": 0.0,
    "degrees": 0.0,
    "translate": 0.0,
    "scale": 0.0,
    "shear": 0.0,
    "perspective": 0.0,
    "flipud": 0.0,
    "fliplr": 0.0,
    "bgr": 0.0,
    "mosaic": 0.0,
    "mixup": 0.0,
    "cutmix": 0.0,
    "copy_paste": 0.0,
    "erasing": 0.0,
    "multi_scale": 0.0,
}


class FeasibilityError(RuntimeError):
    """Raised when cost measurement would not match the frozen protocol."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise FeasibilityError(message)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    require(config["phase"] == 10, "Unexpected phase")
    require(
        config["status"] in {"IN_PROGRESS", "NEEDS_DECISION", "APPROVED_INITIAL_SCREEN", "COMPLETE"},
        "Phase 10 is neither active nor complete",
    )
    require(
        config["resolution_audit"]["candidate_input_sizes"] == [128, 160, 192, 256], "Resolution audit changed"
    )
    baseline = json.loads(project_path(config["baseline_config"]).read_text(encoding="utf-8"))
    require(
        baseline["experiment_id"] == "Y8-UAV-B00" and baseline["status"] == "COMPLETE",
        "Baseline is not complete",
    )
    require(baseline["training"]["epochs"] == 30, "Baseline epoch budget changed")
    require(baseline["training"]["seed"] == 17, "Baseline seed changed")
    require(baseline["training"]["batch"] == 16, "Baseline batch changed")
    require(baseline["training"]["amp"] is False, "Baseline AMP changed")
    require(baseline["environment"]["device"] == "cpu", "Baseline device changed")
    require(
        all(float(value) == 0.0 for value in baseline["training"]["augmentation"].values()),
        "Baseline augmentation changed",
    )
    config["_baseline"] = baseline
    return config


def validate_variant(
    config: Mapping[str, Any], variant_name: str
) -> tuple[dict[str, Any], Path, dict[str, Any]]:
    require(variant_name in config["variants"], f"Unknown variant: {variant_name}")
    variant = dict(config["variants"][variant_name])
    require(variant_name.startswith("resolution_"), "Feasibility is limited to resolution candidates")
    require(variant["geometry"] == "original_polygon_0pct", "Resolution feasibility must keep 0% geometry")
    require(
        int(variant["input_size"]) in config["resolution_audit"]["candidate_input_sizes"],
        "Unregistered input size",
    )
    root = project_path(config["output_root"]) / variant_name
    summary_path = root / "summary.json"
    manifest_path = root / "materialized_manifest.csv"
    dataset_yaml = root / "dataset/dataset.yaml"
    require(
        summary_path.is_file() and manifest_path.is_file() and dataset_yaml.is_file(),
        "Variant is not materialized",
    )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    require(summary["status"] == "PASS", "Variant materialization did not pass")
    require(summary["variant"]["variant_id"] == variant["variant_id"], "Variant ID changed")
    require(summary["materialized_manifest_sha256"] == sha256_file(manifest_path), "Variant manifest changed")
    require(all(summary["checks"].values()), "Variant dataset check failed")
    require(summary["final_event_audit"]["sealed_references"] == 0, "Final event reference found")
    rows = read_csv(manifest_path)
    expected = config["expected_counts"]
    require(len(rows) == expected["total"], "Variant row count changed")
    require(sum(row["future_split"] == "TRAIN" for row in rows) == expected["train"], "Training count changed")
    require(
        sum(row["future_split"] == "VALIDATION" for row in rows) == expected["validation"],
        "Validation count changed",
    )
    require(all(row["augmentation_applied"] == "False" for row in rows), "Augmented row entered feasibility")
    return variant, dataset_yaml, summary


def training_arguments(
    config: Mapping[str, Any], variant: Mapping[str, Any], dataset_yaml: Path, output_root: Path
) -> dict[str, Any]:
    baseline = config["_baseline"]
    return {
        "data": str(dataset_yaml.resolve()),
        "epochs": 1,
        "imgsz": int(variant["input_size"]),
        "batch": baseline["training"]["batch"],
        "device": "cpu",
        "workers": baseline["training"]["workers"],
        "project": str((output_root / "training").resolve()),
        "name": f"{variant['variant_id']}__one_epoch_cost_only__seed17",
        "exist_ok": False,
        "pretrained": True,
        "optimizer": baseline["training"]["optimizer"],
        "seed": 17,
        "deterministic": True,
        "patience": 0,
        "save": False,
        "save_period": -1,
        "cache": False,
        "rect": False,
        "cos_lr": False,
        "close_mosaic": 0,
        "resume": False,
        "amp": False,
        "fraction": 1.0,
        "profile": False,
        "compile": False,
        "overlap_mask": baseline["training"]["overlap_mask"],
        "mask_ratio": baseline["training"]["mask_ratio"],
        "val": True,
        "plots": False,
        "verbose": True,
        **ZERO_AUGMENTATION,
    }


def time_band(projected_minutes: float, config: Mapping[str, Any]) -> str:
    lower, upper = config["resolution_audit"]["approval_band_minutes"]
    if projected_minutes < lower:
        return "WITHIN_TARGET"
    if projected_minutes <= upper:
        return "REQUIRES_MIGUEL_APPROVAL_BEFORE_FULL_RUN"
    return "HARD_STOP_ABOVE_FOUR_HOURS"


def run(config_path: Path, variant_name: str) -> dict[str, Any]:
    config = load_config(config_path)
    require(
        config["status"] != "COMPLETE",
        "Phase 10 is complete; new feasibility execution is blocked",
    )
    variant, dataset_yaml, dataset_summary = validate_variant(config, variant_name)
    variant_output_root = project_path(config["output_root"]) / "feasibility" / variant_name
    result_path = variant_output_root / "result.json"
    require(not result_path.exists(), f"Refusing to overwrite feasibility result: {result_path}")
    output_root = variant_output_root
    if output_root.exists():
        require(
            (output_root / "failed.json").is_file(), f"Unregistered feasibility output exists: {output_root}"
        )
        retry_index = 2
        while (variant_output_root / f"retry_{retry_index:02d}").exists():
            retry_index += 1
        output_root = variant_output_root / f"retry_{retry_index:02d}"
    output_root.mkdir(parents=True)
    baseline = config["_baseline"]
    environment = environment_record(baseline)
    validate_environment(baseline, environment)
    arguments = training_arguments(config, variant, dataset_yaml, output_root)
    settings.update({"sync": False})
    monitor = RuntimeMonitor()
    model = YOLO(str(project_path(baseline["weights"]["local_path"])))
    require(model.task == "segment", "Unexpected model task")
    model.add_callback("on_train_epoch_start", monitor.on_train_epoch_start)
    model.add_callback("on_train_batch_end", monitor.on_train_batch_end)
    model.add_callback("on_train_epoch_end", monitor.on_train_epoch_end)
    model.add_callback("on_val_start", monitor.on_val_start)
    model.add_callback("on_val_batch_end", monitor.on_val_batch_end)
    model.add_callback("on_val_end", monitor.on_val_end)
    started = time.perf_counter()
    try:
        model.train(trainer=ValiditySegmentationTrainer, **arguments)
        wall_seconds = time.perf_counter() - started
        trainer = model.trainer
        resolved = serializable(vars(trainer.args))
        require(str(trainer.device) == "cpu", "Feasibility used the wrong device")
        require(resolved["amp"] is False, "Feasibility enabled AMP")
        require(
            all(float(resolved[name]) == 0.0 for name in ZERO_AUGMENTATION), "Feasibility enabled augmentation"
        )
        require(
            len(monitor.train_seconds) == 1 and len(monitor.validation_seconds) >= 1,
            "Expected one train epoch and at least one validation pass",
        )
        per_epoch_validation_seconds = monitor.validation_seconds[0]
        measured_epoch_seconds = monitor.train_seconds[0] + per_epoch_validation_seconds
        projected_minutes = measured_epoch_seconds * 30 / 60.0
        result = {
            "phase": 10,
            "status": "PASS",
            "variant_name": variant_name,
            "variant_id": variant["variant_id"],
            "input_size": int(variant["input_size"]),
            "purpose": "cost and feasibility only; one-epoch model metrics are prohibited from resolution selection",
            "metrics_used_for_selection": False,
            "dataset_id": variant["dataset_id"],
            "dataset_fingerprint_sha256": dataset_summary["core_dataset_fingerprint_sha256"],
            "environment": environment,
            "timing": {
                "wall_seconds": wall_seconds,
                "train_epoch_seconds": monitor.train_seconds[0],
                "validation_pass_seconds": per_epoch_validation_seconds,
                "extra_final_validation_seconds": monitor.validation_seconds[1:],
                "measured_train_plus_validation_seconds": measured_epoch_seconds,
                "projected_30_epoch_minutes": projected_minutes,
                "projection_method": (
                    "30 times the measured train-plus-validation callback durations; model setup "
                    "excluded"
                ),
                "time_band": time_band(projected_minutes, config),
            },
            "memory": {
                "peak_process_rss_bytes_sampled": monitor.peak_rss_bytes,
                "peak_process_rss_bytes_resource": _platform.peak_rss_native(),
                "final_process_rss_bytes": psutil.Process().memory_info().rss,
            },
            "resolved_training_arguments": resolved,
            "checks": {
                "one_epoch_only": int(resolved["epochs"]) == 1,
                "metrics_ignored": True,
                "same_3242_cases": dataset_summary["counts"]["total"] == 3242,
                "same_2270_972_split": dataset_summary["counts"]["train"] == 2270
                and dataset_summary["counts"]["validation"] == 972,
                "zero_augmentation": True,
                "approved_cpu_backend": resolved["device"] == "cpu",
                "amp_disabled": resolved["amp"] is False,
                "alpha_validity_adapter": isinstance(trainer, ValiditySegmentationTrainer),
                "zero_final_event_references": dataset_summary["final_event_audit"]["sealed_references"] == 0,
                "zero_final_event_source_reads": True,
            },
        }
        write_json(output_root / "draft_result.json", result)
        require(all(result["checks"].values()), "A feasibility check failed")
        write_json(result_path, result)
        logger.info(
            json.dumps(
                {
                    "status": "PASS",
                    "variant": variant_name,
                    "projected_30_epoch_minutes": projected_minutes,
                    "time_band": result["timing"]["time_band"],
                }
            ),
            extra={"flush": True},
        )
        return result
    except Exception:
        write_json(
            output_root / "failed.json",
            {
                "status": "FAILED",
                "variant_name": variant_name,
                "elapsed_seconds": time.perf_counter() - started,
                "metrics_used_for_selection": False,
            },
        )
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run(args.config, args.variant)


if __name__ == "__main__":
    main()
