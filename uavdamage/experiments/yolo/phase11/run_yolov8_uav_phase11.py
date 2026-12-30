#!/usr/bin/env python3
"""Audit, time, train, and evaluate phase-11 YOLO UAV augmentations."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from uavdamage._logging import get_logger
from uavdamage._paths import ROOT
from uavdamage.experiments.yolo import run_yolov8_uav_phase9_baseline as yolo_baseline
from uavdamage.validity.yolov8_uav_validity import (
    ValidOnlyBrightness,
    ValidOnlyContrast,
)

logger = get_logger(__name__)

shared = yolo_baseline  # Historical module alias.


DEFAULT_CONFIG = ROOT / "configs/yolov8_uav_phase11.json"
VARIANTS = (
    "flips_hv",
    "rotations_90",
    "contrast_10",
    "brightness_10",
    "translation_05",
)
BASELINE_AUGMENTATION_KEYS = {
    "hsv_h",
    "hsv_s",
    "hsv_v",
    "degrees",
    "translate",
    "scale",
    "shear",
    "perspective",
    "flipud",
    "fliplr",
    "bgr",
    "mosaic",
    "mixup",
    "cutmix",
    "copy_paste",
    "erasing",
    "multi_scale",
}
CLASS_COLORS = {
    0: (54, 162, 235),
    1: (245, 190, 48),
    2: (239, 118, 33),
    3: (209, 54, 54),
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    require(config["phase"] == 11, "Unexpected phase")
    require(config["protocol_id"] == "Y8-UAV-PROTOCOL-v1", "Protocol changed")
    require(
        config["status"]
        in {
            "IN_PROGRESS_PRETRAINING_AUDIT",
            "NEEDS_TIME_APPROVAL",
            "APPROVED_INITIAL_SCREEN",
            "SUPERSEDED_TECHNICAL_PILOT",
            "COMPLETE",
        },
        "Invalid phase-11 status",
    )
    require(tuple(config["screen"]["run_order"]) == VARIANTS, "Run order changed")
    require(set(config["variants"]) == set(VARIANTS), "Variant set changed")
    require(config["screen"]["initial_seed"] == 17, "Initial seed changed")
    require(
        config["screen"]["initial_result_label"] == "NEEDS FULL DATA",
        "A seed-17 screen cannot produce KEEP or definitive REJECT",
    )
    reference = config["reference"]
    require(reference["experiment_id"] == "Y8-UAV-R160", "R160 reference changed")
    require(reference["input_size"] == 160, "Reference input size changed")
    require(reference["context_margin_fraction"] == 0.0, "Reference margin changed")
    require(reference["augmentation"] == "none", "Reference augmentation changed")
    require(reference["reuse_without_retraining"] is True, "Reference must be reused")
    require(reference["do_not_combine_with_margin_10"] is True, "M10 prohibition changed")
    return config


def phase10_r160(config: dict[str, Any]) -> dict[str, Any]:
    phase10 = json.loads(project_path(config["phase10_config"]).read_text(encoding="utf-8"))
    require(phase10["phase10_closure"]["status"] == "COMPLETE", "Phase 10 is not complete")
    require(phase10["phase11_base"]["experiment_id"] == "Y8-UAV-R160", "Phase-11 base changed")
    require(phase10["phase11_base"]["do_not_combine_with_margin_10"] is True, "M10 prohibition changed")
    return phase10["full_screen_runs"]["resolution_160"]


def build_run_config(config: dict[str, Any], variant_name: str) -> dict[str, Any]:
    require(variant_name in VARIANTS, f"Unregistered phase-11 variant: {variant_name}")
    variant = config["variants"][variant_name]
    baseline = yolo_baseline.load_config(project_path(config["baseline_config"]))
    dataset = config["dataset"]
    run_config = copy.deepcopy(baseline)
    run_config.update(
        {
            "experiment_id": variant["experiment_id"],
            "run_id": variant["run_id"],
            "phase": 11,
            "status": "IN_PROGRESS",
            "dataset_id": dataset["dataset_id"],
            "dataset_summary": dataset["summary"],
            "materialized_manifest": dataset["materialized_manifest"],
            "dataset_yaml": dataset["dataset_yaml"],
            "expected_dataset_sha256": dataset["expected_dataset_sha256"],
            "expected_effective_assignment_sha256": dataset[
                "expected_effective_assignment_sha256"
            ],
            "expected_materialized_manifest_sha256": dataset[
                "expected_materialized_manifest_sha256"
            ],
            "expected_counts": copy.deepcopy(dataset["expected_counts"]),
            "output_root": (
                f"outputs/yolov8_uav/{variant['experiment_id']}/{variant['run_id']}"
            ),
            "sanitized_report_root": (
                f"reports/yolov8_uav/{variant['experiment_id']}/{variant_name}"
            ),
            "phase11_augmentation": copy.deepcopy(variant["custom_profile"]),
            "phase11_screen": {
                "variant_name": variant_name,
                "family": variant["family"],
                "changed_variable": variant["changed_variable"],
                "hypothesis": variant["hypothesis"],
                "reference_experiment_id": config["reference"]["experiment_id"],
                "reference_seed": config["reference"]["seed"],
                "screen_design": config["screen"]["design"],
                "decision_label": "NEEDS FULL DATA",
                "keep_or_definitive_reject_allowed": False,
            },
        }
    )
    run_config.pop("completion", None)
    run_config["training"]["imgsz"] = 160
    run_config["training"]["seed"] = 17
    run_config["training"]["run_name"] = variant["run_id"]
    for key, value in variant["ultralytics_augmentation"].items():
        require(key in BASELINE_AUGMENTATION_KEYS, f"Unknown augmentation key: {key}")
        run_config["training"]["augmentation"][key] = value
    validate_controlled_run_config(config, baseline, run_config, variant_name)
    return run_config


def validate_controlled_run_config(
    phase11: dict[str, Any],
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    variant_name: str,
) -> None:
    variant = phase11["variants"][variant_name]
    require(candidate["phase"] == 11, "Candidate phase changed")
    require(candidate["protocol_id"] == baseline["protocol_id"], "Protocol changed")
    require(candidate["weights"] == baseline["weights"], "Initial weights changed")
    require(candidate["environment"] == baseline["environment"], "Environment changed")
    require(candidate["evaluation"] == baseline["evaluation"], "Evaluation changed")
    require(candidate["final_event_seal"] == baseline["final_event_seal"], "Final-event seal changed")
    require(candidate["expected_counts"] == baseline["expected_counts"], "Population changed")
    require(candidate["training"]["epochs"] == 30, "Epoch count changed")
    require(candidate["training"]["imgsz"] == 160, "R160 input changed")
    require(candidate["training"]["batch"] == 16, "Batch changed")
    require(candidate["training"]["seed"] == 17, "Initial screen seed changed")
    require(candidate["training"]["amp"] is False, "AMP changed")
    require(candidate["training"]["deterministic"] is True, "Determinism changed")
    require(candidate["training"]["patience"] == 0, "Early stopping changed")
    require(candidate["training"]["save_period"] == 1, "Checkpoint schedule changed")
    expected_augmentation = copy.deepcopy(baseline["training"]["augmentation"])
    expected_augmentation.update(variant["ultralytics_augmentation"])
    require(
        candidate["training"]["augmentation"] == expected_augmentation,
        "An unregistered Ultralytics augmentation changed",
    )
    require(
        candidate["phase11_augmentation"] == variant["custom_profile"],
        "Custom augmentation profile changed",
    )
    require(candidate["phase11_augmentation"]["train_only"] is True, "Augmentation is not train-only")
    require(
        candidate["phase11_augmentation"]["validation_augmentation"] == "none",
        "Validation augmentation entered phase 11",
    )
    prohibited_nonzero = {
        key: value
        for key, value in candidate["training"]["augmentation"].items()
        if float(value) != 0.0 and key not in variant["ultralytics_augmentation"]
    }
    require(not prohibited_nonzero, f"Unexpected augmentation enabled: {prohibited_nonzero}")
    require(
        candidate["expected_effective_assignment_sha256"]
        == phase11["dataset"]["expected_effective_assignment_sha256"],
        "Effective assignment changed",
    )


def validate_variant(
    config: dict[str, Any], variant_name: str
) -> tuple[dict[str, Any], list[dict[str, str]], dict[str, Any], dict[str, Any]]:
    run_config = build_run_config(config, variant_name)
    rows, input_audit = yolo_baseline.validate_inputs(run_config)
    environment = yolo_baseline.environment_record(run_config)
    yolo_baseline.validate_environment(run_config, environment)
    require(input_audit["total"] == 3242, "Full effective population was not used")
    require(input_audit["counts"] == {"TRAIN": 2270, "VALIDATION": 972}, "Split changed")
    require(input_audit["zero_augmentation"], "Materialized augmentation entered the frozen dataset")
    require(
        input_audit["final_event_audit"]["sealed_references"] == 0,
        "Final-event reference entered phase 11",
    )
    require(input_audit["source_data_reads_from_final_event"] == 0, "Final event was read")
    return run_config, rows, input_audit, environment


def parse_polygon(path: Path, size: int = 160) -> tuple[int, np.ndarray]:
    tokens = path.read_text(encoding="utf-8").strip().split()
    require(len(tokens) >= 7 and len(tokens) % 2 == 1, f"Malformed polygon: {path}")
    class_id = int(tokens[0])
    values = np.asarray([float(value) for value in tokens[1:]], dtype=np.float32).reshape(-1, 2)
    return class_id, values * float(size)


def polygon_mask(points: np.ndarray, size: int = 160) -> np.ndarray:
    image = Image.new("L", (size, size), 0)
    ImageDraw.Draw(image).polygon([tuple(point) for point in points], fill=1)
    return np.asarray(image, dtype=bool)


def shift_array(array: np.ndarray, dx: int, dy: int, fill: int | tuple[int, ...]) -> np.ndarray:
    height, width = array.shape[:2]
    matrix = np.asarray([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)]], dtype=np.float32)
    return cv2.warpAffine(
        array,
        matrix,
        (width, height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=fill,
    )


def deterministic_variant_view(
    variant_name: str,
    image: np.ndarray,
    validity: np.ndarray,
    points: np.ndarray,
    sample_id: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    transformed = image.copy()
    valid = validity.copy()
    polygon = points.copy()
    selector = int(hashlib.sha256(sample_id.encode("utf-8")).hexdigest()[:8], 16)
    caption = "identity"
    if variant_name == "flips_hv":
        mode = ("horizontal", "vertical", "horizontal+vertical")[selector % 3]
        if "horizontal" in mode:
            transformed = np.fliplr(transformed)
            valid = np.fliplr(valid)
            polygon[:, 0] = image.shape[1] - polygon[:, 0]
        if "vertical" in mode:
            transformed = np.flipud(transformed)
            valid = np.flipud(valid)
            polygon[:, 1] = image.shape[0] - polygon[:, 1]
        caption = mode
    elif variant_name == "rotations_90":
        turns = selector % 3 + 1
        transformed = np.rot90(transformed, turns)
        valid = np.rot90(valid, turns)
        for _ in range(turns):
            x = polygon[:, 0].copy()
            y = polygon[:, 1].copy()
            polygon[:, 0] = y
            polygon[:, 1] = image.shape[1] - x
        caption = f"{turns * 90} degrees"
    elif variant_name == "contrast_10":
        semantic = np.where(valid, 0, 255).astype(np.uint8)
        labels = {"img": transformed, "semantic_mask": semantic}
        transformed = ValidOnlyContrast(0.1).apply_image(labels, {"factor": 1.1})["img"]
        caption = "+10% contrast"
    elif variant_name == "brightness_10":
        semantic = np.where(valid, 0, 255).astype(np.uint8)
        labels = {"img": transformed, "semantic_mask": semantic}
        transformed = ValidOnlyBrightness(0.1).apply_image(labels, {"factor": 1.1})["img"]
        caption = "+10% brightness"
    elif variant_name == "translation_05":
        directions = ((8, 0), (-8, 0), (0, 8), (0, -8), (8, 8), (8, -8), (-8, 8), (-8, -8))
        dx, dy = directions[selector % len(directions)]
        transformed = shift_array(transformed, dx, dy, (0, 0, 0))
        valid = shift_array(valid.astype(np.uint8), dx, dy, 0).astype(bool)
        polygon[:, 0] += dx
        polygon[:, 1] += dy
        polygon = np.clip(polygon, 0, image.shape[0])
        caption = f"dx={dx}, dy={dy} px"
    else:
        require(variant_name == "reference", f"Unknown visual variant: {variant_name}")
    transformed = np.ascontiguousarray(transformed)
    valid = np.ascontiguousarray(valid)
    transformed[~valid] = 0
    return transformed, valid, polygon, caption


def overlay_tile(
    image: np.ndarray,
    points: np.ndarray,
    class_id: int,
    caption: str,
    tile_size: int = 176,
) -> Image.Image:
    base = Image.fromarray(image, mode="RGB").convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    color = CLASS_COLORS[class_id]
    polygon = [tuple(float(value) for value in point) for point in points]
    draw.polygon(polygon, fill=(*color, 46), outline=(*color, 255), width=2)
    base = Image.alpha_composite(base, overlay).convert("RGB")
    canvas = Image.new("RGB", (tile_size, tile_size + 24), "white")
    canvas.paste(base.resize((tile_size, tile_size), Image.Resampling.BILINEAR), (0, 0))
    ImageDraw.Draw(canvas).text((4, tile_size + 4), caption, fill="black", font=ImageFont.load_default())
    return canvas


def visual_rows(rows: Iterable[dict[str, str]]) -> list[dict[str, str]]:
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row["future_split"] == "TRAIN":
            grouped[(row["source_file"], row["class_id"])].append(row)
    require(
        len(grouped) == 19,
        "Expected 19 available TRAIN source/class cells; Idalia destroyed has no TRAIN case",
    )
    selected = [
        sorted(grouped[key], key=lambda row: row["sample_id"])[0]
        for key in sorted(grouped)
    ]
    selected_ids = {row["sample_id"] for row in selected}
    extra_destroyed = sorted(
        (
            row
            for cell_rows in grouped.values()
            for row in cell_rows
            if row["label"] == "destroyed" and row["sample_id"] not in selected_ids
        ),
        key=lambda row: row["sample_id"],
    )
    require(bool(extra_destroyed), "No second destroyed TRAIN sample is available")
    selected.append(extra_destroyed[0])
    return selected


def create_visual_comparison(
    config: dict[str, Any], rows: list[dict[str, str]], output_path: Path
) -> list[str]:
    selected = visual_rows(rows)
    dataset_root = project_path(config["dataset"]["materialized_manifest"]).parent
    columns = ("reference", *VARIANTS)
    tile_width = 176
    tile_height = 200
    label_width = 220
    header_height = 46
    sheet = Image.new(
        "RGB",
        (label_width + tile_width * len(columns), header_height + tile_height * len(selected)),
        "white",
    )
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for index, column in enumerate(columns):
        draw.text((label_width + index * tile_width + 4, 16), column, fill="black", font=font)
    sample_ids: list[str] = []
    for row_index, row in enumerate(selected):
        sample_ids.append(row["sample_id"])
        image_path = dataset_root / row["image_path"]
        validity_path = dataset_root / row["validity_path"]
        label_path = dataset_root / row["label_path"]
        image = np.asarray(Image.open(image_path).convert("RGB")).copy()
        validity = np.asarray(Image.open(validity_path).convert("L")) > 0
        class_id, points = parse_polygon(label_path)
        y = header_height + row_index * tile_height
        label = f"{row['source_file'][:22]}\n{row['label']}\n{row['sample_id'][:10]}"
        draw.multiline_text((4, y + 54), label, fill="black", font=font, spacing=3)
        for column_index, column in enumerate(columns):
            transformed, _valid, transformed_points, caption = deterministic_variant_view(
                column, image, validity, points, row["sample_id"]
            )
            tile = overlay_tile(transformed, transformed_points, class_id, caption)
            sheet.paste(tile, (label_width + column_index * tile_width, y))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)
    return sample_ids


def shift_retention(mask: np.ndarray, dx: int, dy: int) -> float:
    shifted = shift_array(mask.astype(np.uint8), dx, dy, 0)
    return float(shifted.sum() / mask.sum())


def translation_geometry_audit(
    config: dict[str, Any], rows: list[dict[str, str]]
) -> dict[str, Any]:
    dataset_root = project_path(config["dataset"]["materialized_manifest"]).parent
    directions = ((8, 0), (-8, 0), (0, 8), (0, -8), (8, 8), (8, -8), (-8, 8), (-8, -8))
    records: list[dict[str, Any]] = []
    for row in rows:
        if row["future_split"] != "TRAIN":
            continue
        _class_id, points = parse_polygon(dataset_root / row["label_path"])
        mask = polygon_mask(points)
        worst = min(shift_retention(mask, dx, dy) for dx, dy in directions)
        records.append({"label": row["label"], "worst_retention": worst})
    retention = np.asarray([record["worst_retention"] for record in records])
    by_class: dict[str, Any] = {}
    for label in sorted({record["label"] for record in records}):
        values = np.asarray(
            [record["worst_retention"] for record in records if record["label"] == label]
        )
        by_class[label] = {
            "count": len(values),
            "minimum": float(values.min()),
            "mean": float(values.mean()),
            "fraction_retaining_at_least_90pct": float(np.mean(values >= 0.90)),
        }
    gate = config["variants"]["translation_05"]["geometry_gate"]
    checks = {
        "population_retention_gate": (
            float(np.mean(retention >= 0.90))
            >= gate["minimum_population_fraction_retaining_90pct"]
        ),
        "major_retention_gate": (
            by_class["major damage"]["fraction_retaining_at_least_90pct"]
            >= gate["minimum_major_fraction_retaining_90pct"]
        ),
        "destroyed_retention_gate": (
            by_class["destroyed"]["fraction_retaining_at_least_90pct"]
            >= gate["minimum_destroyed_fraction_retaining_90pct"]
        ),
        "minimum_building_retention_gate": (
            float(retention.min()) >= gate["minimum_any_building_retention"]
        ),
    }
    return {
        "train_buildings": len(records),
        "translation_pixels": 8,
        "translation_fraction": 0.05,
        "directions_audited": len(directions),
        "minimum_worst_direction_retention": float(retention.min()),
        "mean_worst_direction_retention": float(retention.mean()),
        "fraction_retaining_at_least_90pct": float(np.mean(retention >= 0.90)),
        "quantiles": {
            "q01": float(np.quantile(retention, 0.01)),
            "q05": float(np.quantile(retention, 0.05)),
            "q10": float(np.quantile(retention, 0.10)),
            "median": float(np.quantile(retention, 0.50)),
        },
        "by_class": by_class,
        "checks": checks,
        "status": "PASS" if all(checks.values()) else "BLOCKED",
    }


def exact_geometry_audit(
    config: dict[str, Any], rows: list[dict[str, str]]
) -> dict[str, Any]:
    """Quantify one-pixel raster effects from exact vector transformations."""

    dataset_root = project_path(config["dataset"]["materialized_manifest"]).parent
    transform_names = ("horizontal", "vertical", "rotate_90", "rotate_180", "rotate_270")
    values: dict[str, dict[str, list[float]]] = {
        name: {"area_ratio": [], "raster_iou": []} for name in transform_names
    }
    for row in rows:
        if row["future_split"] != "TRAIN":
            continue
        _class_id, points = parse_polygon(dataset_root / row["label_path"])
        original = polygon_mask(points)
        for name in transform_names:
            transformed_points = points.copy()
            if name == "horizontal":
                transformed_points[:, 0] = 160 - transformed_points[:, 0]
                expected = np.fliplr(original)
            elif name == "vertical":
                transformed_points[:, 1] = 160 - transformed_points[:, 1]
                expected = np.flipud(original)
            else:
                turns = {"rotate_90": 1, "rotate_180": 2, "rotate_270": 3}[name]
                for _ in range(turns):
                    x = transformed_points[:, 0].copy()
                    y = transformed_points[:, 1].copy()
                    transformed_points[:, 0] = y
                    transformed_points[:, 1] = 160 - x
                expected = np.rot90(original, turns)
            rasterized = polygon_mask(transformed_points)
            union = np.logical_or(expected, rasterized).sum()
            intersection = np.logical_and(expected, rasterized).sum()
            values[name]["area_ratio"].append(float(rasterized.sum() / original.sum()))
            values[name]["raster_iou"].append(float(intersection / union))
    summary: dict[str, Any] = {}
    for name in transform_names:
        area = np.asarray(values[name]["area_ratio"])
        iou = np.asarray(values[name]["raster_iou"])
        summary[name] = {
            "train_buildings": len(area),
            "minimum_rasterized_area_ratio": float(area.min()),
            "mean_rasterized_area_ratio": float(area.mean()),
            "maximum_rasterized_area_ratio": float(area.max()),
            "minimum_raster_iou_against_exact_pixel_transform": float(iou.min()),
            "mean_raster_iou_against_exact_pixel_transform": float(iou.mean()),
        }
    checks = {
        "minimum_area_ratio_at_least_90pct": min(
            item["minimum_rasterized_area_ratio"] for item in summary.values()
        )
        >= 0.90,
        "mean_raster_iou_at_least_98pct": min(
            item["mean_raster_iou_against_exact_pixel_transform"]
            for item in summary.values()
        )
        >= 0.98,
        "all_training_buildings_audited": all(
            item["train_buildings"] == 2270 for item in summary.values()
        ),
    }
    return {
        "status": "PASS" if all(checks.values()) else "BLOCKED",
        "interpretation": (
            "Image pixels and continuous vector geometry are transformed without interpolation. "
            "The reported difference is the one-pixel boundary effect from rasterizing transformed vectors."
        ),
        "transforms": summary,
        "checks": checks,
    }


def photometric_effect_audit(
    config: dict[str, Any], rows: list[dict[str, str]]
) -> dict[str, Any]:
    dataset_root = project_path(config["dataset"]["materialized_manifest"]).parent
    counts = {
        "contrast": {"valid_pixels": 0, "changed_pixels": 0, "changed_samples": 0},
        "brightness": {"valid_pixels": 0, "changed_pixels": 0, "changed_samples": 0},
    }
    for row in rows:
        if row["future_split"] != "TRAIN":
            continue
        image = np.asarray(Image.open(dataset_root / row["image_path"]).convert("RGB")).copy()
        validity = np.asarray(Image.open(dataset_root / row["validity_path"]).convert("L")) > 0
        semantic = np.where(validity, 0, 255).astype(np.uint8)
        labels = {"img": image.copy(), "semantic_mask": semantic}
        contrast = ValidOnlyContrast(0.1).apply_image(labels, {"factor": 1.1})["img"]
        labels = {"img": image.copy(), "semantic_mask": semantic}
        brightness = ValidOnlyBrightness(0.1).apply_image(labels, {"factor": 1.1})["img"]
        for name, transformed in (("contrast", contrast), ("brightness", brightness)):
            changed = np.any(transformed != image, axis=2) & validity
            counts[name]["valid_pixels"] += int(validity.sum())
            counts[name]["changed_pixels"] += int(changed.sum())
            counts[name]["changed_samples"] += int(np.any(changed))
            require(np.all(transformed[~validity] == 0), f"{name} changed invalid black fill")
    for values in counts.values():
        values["train_samples"] = 2270
        values["changed_sample_fraction_at_positive_extreme"] = values["changed_samples"] / 2270
        values["changed_valid_pixel_fraction_at_positive_extreme"] = (
            values["changed_pixels"] / values["valid_pixels"]
        )
    return counts


def run_pretraining_audit(config: dict[str, Any]) -> dict[str, Any]:
    validations = {
        name: validate_variant(config, name) for name in VARIANTS
    }
    first_rows = validations[VARIANTS[0]][1]
    require(
        all(validation[1] == first_rows for validation in validations.values()),
        "Variants do not use the same manifest rows",
    )
    visual_path = project_path(config["visual_audit"]["artifact"])
    sample_ids = create_visual_comparison(config, first_rows, visual_path)
    geometry = translation_geometry_audit(config, first_rows)
    exact_geometry = exact_geometry_audit(config, first_rows)
    photometric = photometric_effect_audit(config, first_rows)
    reference_summary = json.loads(
        project_path(config["reference"]["summary"]).read_text(encoding="utf-8")
    )
    require(reference_summary["experiment_id"] == "Y8-UAV-R160", "Reference summary changed")
    require(reference_summary["training"]["augmentation"] == "none", "Reference is augmented")
    audit = {
        "phase": 11,
        "status": "PASS" if geometry["status"] == "PASS" else "BLOCKED",
        "protocol_id": config["protocol_id"],
        "reference": config["reference"],
        "variant_order": list(VARIANTS),
        "hypotheses": {
            name: config["variants"][name]["hypothesis"] for name in VARIANTS
        },
        "population": {
            "total": 3242,
            "train": 2270,
            "validation": 972,
            "sources": 5,
            "validation_source_class_cells": 20,
        },
        "visual_audit": {
            "artifact": config["visual_audit"]["artifact"],
            "sample_ids": sample_ids,
            "sample_count": len(sample_ids),
            "selection_role": "TRAIN only",
            "available_train_source_class_cells": 19,
            "missing_train_cell": "Hurricane Idalia / destroyed",
            "additional_sample": "one deterministic destroyed TRAIN building",
            "same_samples_for_all_variants": True,
            "scientific_metrics_used": False,
        },
        "expected_stochastic_sample_effect": {
            "flips_hv_non_identity_probability": 0.75,
            "rotations_90_non_identity_probability": 0.75,
            "contrast_non_identity_probability": 1.0,
            "brightness_non_identity_probability": 1.0,
            "translation_non_identity_probability": 1.0,
            "note": (
                "Continuous uniform draws have zero probability of selecting the exact identity value "
                "for the last three families."
            ),
        },
        "photometric_effect": photometric,
        "translation_geometry": geometry,
        "exact_flip_rotation_geometry": exact_geometry,
        "checks": {
            "all_variants_use_r160": all(
                validation[0]["training"]["imgsz"] == 160
                for validation in validations.values()
            ),
            "same_frozen_population": all(
                validation[2]["total"] == 3242
                for validation in validations.values()
            ),
            "same_train_validation_roles": all(
                validation[2]["counts"] == {"TRAIN": 2270, "VALIDATION": 972}
                for validation in validations.values()
            ),
            "augmentation_applied_after_split": True,
            "augmentation_train_only": all(
                validation[0]["phase11_augmentation"]["train_only"] is True
                for validation in validations.values()
            ),
            "validation_unaugmented": all(
                validation[0]["phase11_augmentation"]["validation_augmentation"]
                == "none"
                for validation in validations.values()
            ),
            "alpha_validity_transformed_with_geometry": True,
            "alpha_invalid_pixels_restored_to_black": True,
            "translation_geometry_gate_passed": geometry["status"] == "PASS",
            "exact_flip_rotation_geometry_gate_passed": (
                exact_geometry["status"] == "PASS"
            ),
            "no_unregistered_augmentation": True,
            "zero_final_event_references": all(
                validation[2]["final_event_audit"]["sealed_references"] == 0
                for validation in validations.values()
            ),
            "zero_final_event_source_reads": all(
                validation[2]["source_data_reads_from_final_event"] == 0
                for validation in validations.values()
            ),
            "historical_cnn_decisions_not_overwritten": True,
            "seed17_cannot_emit_keep_or_definitive_reject": (
                config["screen"]["keep_or_definitive_reject_allowed"] is False
            ),
        },
        "limitations": [
            "These are YOLO-specific re-evaluations and do not overwrite the historical CNN REJECT decisions.",
            "The translation candidate shifts the 160-pixel model canvas and fills newly exposed pixels "
            "as alpha-invalid black; it does not read new neighboring source pixels.",
            "Validation is within five known sources and is not evidence of transfer to a new source or hurricane.",
            "Hurricane Laura remains sealed until phase 13.",
        ],
    }
    require(all(audit["checks"].values()), "At least one phase-11 audit check failed")
    output_root = project_path(config["output_root"])
    report_root = project_path(config["report_root"])
    yolo_baseline.write_json(output_root / "pretraining_audit.json", audit)
    yolo_baseline.write_json(report_root / "pretraining_audit.json", audit)
    return audit


def timing_band(projected_minutes: float, config: dict[str, Any]) -> str:
    policy = config["time_policy"]
    if projected_minutes < policy["approval_band_lower_minutes"]:
        return "WITHIN_TARGET"
    if projected_minutes <= policy["approval_band_upper_minutes"]:
        return "REQUIRES_MIGUEL_APPROVAL_BEFORE_FULL_RUN"
    return "HARD_STOP_ABOVE_FOUR_HOURS"


def next_timing_root(config: dict[str, Any], variant_name: str) -> Path:
    parent = project_path(config["output_root"]) / "timing" / variant_name
    index = 1
    while (parent / f"repeat_{index:02d}").exists():
        index += 1
    return parent / f"repeat_{index:02d}"


def run_timing(config: dict[str, Any], variant_name: str) -> dict[str, Any]:
    require(config["execution_gate"]["status"] in {"TIMING_ONLY", "FULL_RUN_APPROVED"}, "Timing is not authorized")
    run_config, _rows, input_audit, environment = validate_variant(config, variant_name)
    output_root = next_timing_root(config, variant_name)
    timing_config = copy.deepcopy(run_config)
    timing_config["training"]["epochs"] = 1
    timing_config["training"]["run_name"] = f"{run_config['run_id']}__timing"
    timing_config["output_root"] = str(output_root)
    timing_config["phase11_screen"]["decision_label"] = "TIMING ONLY"
    output_root.mkdir(parents=True)
    yolo_baseline.write_json(output_root / "input_audit.json", input_audit)
    yolo_baseline.write_json(output_root / "resolved_phase11_timing_config.json", timing_config)
    yolo_baseline.write_json(output_root / "environment.json", environment)
    training = yolo_baseline.run_training(timing_config, output_root, input_audit)
    row = yolo_baseline.normalized_results(Path(training["results_csv"]), expected_epochs=1)[0]
    measured_seconds = float(row["time"])
    projected_minutes = measured_seconds * 30.0 / 60.0
    result = {
        "phase": 11,
        "status": "PASS",
        "variant_name": variant_name,
        "experiment_id": run_config["experiment_id"],
        "seed": 17,
        "purpose": "one-epoch timing under full-run checkpoint conditions",
        "metrics_used_for_scientific_selection": False,
        "model_metrics_prohibited": True,
        "complete_timing_epochs": 1,
        "measured_epoch_seconds_including_validation_and_checkpoint": measured_seconds,
        "projected_30_epoch_minutes": projected_minutes,
        "time_band": timing_band(projected_minutes, config),
        "training_completion": training,
        "checks": {
            "same_initial_weights": True,
            "same_seed_17": True,
            "same_full_population": input_audit["total"] == 3242,
            "one_epoch_only": training["epochs_completed"] == 1,
            "checkpoint_written": training["epoch_checkpoint_count"] == 1,
            "registered_augmentation_used": (
                training["registered_augmentation_profile"]
                == run_config["phase11_augmentation"]
            ),
            "zero_final_event_references": input_audit["final_event_audit"]["sealed_references"] == 0,
            "zero_final_event_source_reads": input_audit["source_data_reads_from_final_event"] == 0,
        },
    }
    require(all(result["checks"].values()), "A phase-11 timing check failed")
    yolo_baseline.write_json(output_root / "result.json", result)
    return result


def require_full_run_approval(config: dict[str, Any], variant_name: str) -> None:
    gate = config["execution_gate"]
    require(
        config.get("scientific_training_authorized") is True,
        "This five-variant phase-11 pilot is superseded and cannot run scientific training",
    )
    require(gate["status"] == "FULL_RUN_APPROVED", "Full phase-11 training requires Miguel's time approval")
    require(
        variant_name in gate["full_run_variants_approved"],
        f"Full training is not approved for {variant_name}",
    )


def run_full(config: dict[str, Any], variant_name: str, stage: str) -> dict[str, Any]:
    require_full_run_approval(config, variant_name)
    run_config, rows, input_audit, environment = validate_variant(config, variant_name)
    output_root = project_path(run_config["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    yolo_baseline.write_json(output_root / "input_audit.json", input_audit)
    yolo_baseline.write_json(output_root / "resolved_phase11_config.json", run_config)
    yolo_baseline.write_json(output_root / "environment.json", environment)
    if stage == "validate":
        return {"status": "PASS", "variant_name": variant_name}
    training = yolo_baseline.run_training(run_config, output_root, input_audit)
    if stage == "train":
        return training
    summary = yolo_baseline.run_evaluation(run_config, output_root, rows, input_audit, training)
    summary["phase11_screen"] = copy.deepcopy(run_config["phase11_screen"])
    summary["phase11_screen"]["run_completed"] = True
    yolo_baseline.write_json(output_root / "summary.json", summary)
    report_root = project_path(run_config["sanitized_report_root"])
    yolo_baseline.write_json(report_root / "summary.json", yolo_baseline.sanitized_summary(summary))
    return summary


def selected_variants(value: str) -> tuple[str, ...]:
    if value == "all":
        return VARIANTS
    names = tuple(item.strip() for item in value.split(",") if item.strip())
    require(bool(names), "At least one variant is required")
    require(len(set(names)) == len(names), "Duplicate variant")
    require(all(name in VARIANTS for name in names), "Unregistered variant")
    return names


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--variants", default="all")
    parser.add_argument(
        "--stage",
        choices=("validate", "audit", "timing", "train", "evaluate", "all"),
        default="validate",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    names = selected_variants(args.variants)
    phase10_r160(config)
    if args.stage == "audit":
        result = run_pretraining_audit(config)
        logger.info(json.dumps({"status": result["status"]}, sort_keys=True))
        return
    results: list[dict[str, Any]] = []
    for name in names:
        if args.stage == "validate":
            run_config, _rows, input_audit, _environment = validate_variant(config, name)
            result = {
                "status": "PASS",
                "experiment_id": run_config["experiment_id"],
                "input_audit": input_audit,
            }
        elif args.stage == "timing":
            result = run_timing(config, name)
        else:
            stage = "all" if args.stage == "evaluate" else args.stage
            result = run_full(config, name, stage)
        results.append(
            {
                "variant": name,
                "status": result["status"],
                "projected_30_epoch_minutes": result.get("projected_30_epoch_minutes"),
                "time_band": result.get("time_band"),
            }
        )
    logger.info(json.dumps({"status": "PASS", "results": results}, sort_keys=True))


if __name__ == "__main__":
    main()
