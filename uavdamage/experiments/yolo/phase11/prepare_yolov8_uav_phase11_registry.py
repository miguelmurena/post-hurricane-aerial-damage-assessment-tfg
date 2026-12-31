#!/usr/bin/env python3
"""Prepare the full-registry YOLO UAV phase-11 audit without training models."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import rasterio
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps
from rasterio.enums import Resampling

from uavdamage._logging import get_logger
from uavdamage import _platform
from uavdamage._paths import ROOT
from uavdamage.data.build_yolov8_uav_master_manifest import (
    Bounds,
    alpha_band_index,
    clip_bounds,
    render_crop,
)
from uavdamage.experiments.preprocessing.run_uav_p05_polygon_alignment_experiment import (
    choose_nearest_adjustment,
    load_and_validate_adjustments,
    polygon_containment_in_bounds,
    translate_polygon,
)
from uavdamage.validity.validate_yolov8_uav_final_event_seal import audit_manifest, load_seal

logger = get_logger(__name__)


DEFAULT_CONFIG = ROOT / "configs/yolov8_uav_phase11_registry_repeat.json"
EXPECTED_COUNTS = {
    "train": 2270,
    "validation": 972,
    "total": 3242,
    "sources": 5,
    "validation_source_class_cells": 20,
}
METRICS = (
    "equal_source_macro_f1",
    "pooled_macro_f1",
    "pooled_weighted_f1",
    "balanced_accuracy",
    "major_recall",
    "destroyed_recall",
    "combined_major_destroyed_recall",
    "dangerous_false_negative_count",
    "building_coverage",
    "ignore_aware_mask_map50_95",
    "ignore_aware_dice",
    "ignore_aware_foreground_mean_iou",
)
CLASS_COLORS = {
    0: (52, 152, 219),
    1: (245, 190, 48),
    2: (239, 118, 33),
    3: (209, 54, 54),
}
PIL_RESAMPLING = getattr(Image, "Resampling", Image)
PIL_BILINEAR = PIL_RESAMPLING.BILINEAR
PIL_NEAREST = PIL_RESAMPLING.NEAREST


class PreparationError(RuntimeError):
    """Raised when a frozen phase-11 preparation invariant changes."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise PreparationError(message)


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    require(bool(rows), f"Cannot write an empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    require(all(list(row) == fields for row in rows), f"CSV fields changed within {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    require(config["phase"] == 11, "Unexpected phase")
    require(
        config["status"] == "INDIVIDUAL_CANDIDATE_WORKFLOW_READY",
        "Individual-candidate workflow status changed",
    )
    require(config["scientific_training_authorized"] is False, "Scientific training was authorized silently")
    require(config["protocol_id"] == "Y8-UAV-PROTOCOL-v1", "Protocol changed")
    require(config["reference"]["experiment_id"] == "Y8-UAV-B00", "B00 is not the phase-11 control")
    require(config["reference"]["input_size"] == 96, "B00 input size changed")
    require(config["fixed_protocol"]["initial_seed"] == 17, "Initial seed changed")
    require(config["fixed_protocol"]["one_seed_keep_allowed"] is False, "One seed may not emit KEEP")
    require(config["dataset"]["expected_counts"] == EXPECTED_COUNTS, "Frozen counts changed")
    workflow = config["approved_pretraining_decisions"]["individual_candidate_workflow"]
    require(workflow["one_logical_candidate_per_chat"] is True, "Candidate batching was re-enabled")
    require(workflow["advance_automatically"] is False, "Automatic candidate advance was enabled")
    require(
        workflow["next_candidate"] == "Y8-UAV-P02-AUTOCONTRAST",
        "Unexpected active phase-11 candidate",
    )
    require(workflow["timing_epoch_authorized"] is False, "Timing was authorized silently")
    require(workflow["scientific_training_authorized"] is False, "Training was authorized silently")
    logical_ids = [
        variant["logical_id"]
        for family in config["families"].values()
        for variant in family["variants"]
    ]
    require(len(logical_ids) == 67, f"Expected 67 logical rows, found {len(logical_ids)}")
    require(len(set(logical_ids)) == len(logical_ids), "Logical variant IDs are not unique")
    return config


def flatten_matrix(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for family_id, family in config["families"].items():
        for variant in family["variants"]:
            rows.append(
                {
                    "family": family_id,
                    "logical_id": variant["logical_id"],
                    "name": variant["name"],
                    "historical_decision": family["historical_decision"],
                    "control": family["control"],
                    "mode": variant["mode"],
                    "canonical_run_id": variant.get("canonical_run_id", ""),
                    "canonical_dataset_id": variant.get("canonical_dataset_id", ""),
                    "definition": variant["definition"],
                    "configured_preparation_state": variant["preparation_state"],
                    "audited_preparation_state": variant["preparation_state"],
                    "projected_minutes": "",
                    "cost_gate": "NOT_APPLICABLE",
                    "scientific_training_authorized": False,
                    "result_decision": "NOT_RUN",
                }
            )
    return rows


def validate_frozen_dataset(
    config: Mapping[str, Any],
) -> tuple[list[dict[str, str]], dict[str, dict[str, str]], dict[str, Any]]:
    dataset = config["dataset"]
    manifest_path = project_path(dataset["materialized_manifest"])
    require(
        sha256_file(manifest_path) == dataset["expected_materialized_manifest_sha256"],
        "Materialized manifest changed",
    )
    rows = read_csv(manifest_path)
    require(len(rows) == EXPECTED_COUNTS["total"], "Effective population changed")
    require(
        Counter(row["future_split"] for row in rows) == {"TRAIN": 2270, "VALIDATION": 972},
        "Split counts changed",
    )
    require(len({row["source_file"] for row in rows}) == 5, "Source count changed")
    require(
        len({(row["source_file"], row["class_id"]) for row in rows if row["future_split"] == "VALIDATION"})
        == 20,
        "Validation source/class cells changed",
    )
    require(
        all(row["augmentation_applied"] == "False" for row in rows),
        "Materialized augmentation entered the frozen data",
    )
    require(all(row["dark_rgb_validity_used"] == "False" for row in rows), "Dark RGB entered the B00 control")
    require(
        all(row["global_auto_contrast_applied"] == "False" for row in rows),
        "Auto-contrast entered the B00 control",
    )
    require(
        all(row["median_3x3_applied"] == "False" for row in rows), "Median filtering entered the B00 control"
    )
    train = [row for row in rows if row["future_split"] == "TRAIN"]
    validation = [row for row in rows if row["future_split"] == "VALIDATION"]
    for field in ("sample_id", "building_id", "building_group_id", "split_group_id"):
        require(not {row[field] for row in train} & {row[field] for row in validation}, f"Leakage in {field}")
    summary = json.loads(project_path(dataset["dataset_summary"]).read_text(encoding="utf-8"))
    require(
        summary["effective_assignment_fingerprint_sha256"] == dataset["expected_effective_assignment_sha256"],
        "Effective assignment fingerprint changed",
    )
    master_rows = {row["sample_id"]: row for row in read_csv(project_path(dataset["master_manifest"]))}
    require(
        set(row["sample_id"] for row in rows) <= master_rows.keys(),
        "A materialized row is absent from the master manifest",
    )
    seal, rules = load_seal(project_path(config["final_event_seal"]))
    final_event = audit_manifest(manifest_path, rules)
    require(final_event["sealed_references"] == 0, "Final event entered phase 11")
    return rows, master_rows, {"dataset_summary": summary, "seal": seal, "final_event_audit": final_event}


def baseline_variability(config: Mapping[str, Any]) -> dict[str, Any]:
    source = json.loads(project_path(config["baseline_variability"]["source"]).read_text(encoding="utf-8"))
    runs = sorted(
        (run for run in source["runs"] if run["experiment_id"] == "Y8-UAV-B00"),
        key=lambda run: int(run["seed"]),
    )
    require([int(run["seed"]) for run in runs] == [17, 29, 43], "B00 variability seeds changed")
    metric_rows: dict[str, Any] = {}
    for metric in METRICS:
        values = [float(run[metric]) for run in runs]
        observed_range = max(values) - min(values)
        metric_rows[metric] = {
            "values_by_seed": {str(run["seed"]): float(run[metric]) for run in runs},
            "mean": float(np.mean(values)),
            "sample_standard_deviation": float(np.std(values, ddof=1)),
            "maximum_pairwise_range": float(observed_range),
        }
    source_names = sorted(runs[0]["source_macro_f1"])
    source_ranges = {}
    for name in source_names:
        values = [float(run["source_macro_f1"][name]) for run in runs]
        source_ranges[name] = {
            "values_by_seed": {str(run["seed"]): float(run["source_macro_f1"][name]) for run in runs},
            "maximum_pairwise_range": float(max(values) - min(values)),
        }
    primary_range = metric_rows["equal_source_macro_f1"]["maximum_pairwise_range"]
    seed17 = next(run for run in runs if int(run["seed"]) == 17)
    return {
        "status": "FROZEN_BEFORE_CANDIDATE_RESULTS",
        "method": config["baseline_variability"]["threshold_method"],
        "seeds": [17, 29, 43],
        "metrics": metric_rows,
        "source_macro_f1": source_ranges,
        "seed17_reference": {key: seed17[key] for key in ("seed", *METRICS, "source_macro_f1")},
        "decision_boundaries": {
            "strong_improvement_equal_source_macro_f1_delta_strictly_greater_than": float(primary_range),
            "large_deterioration_equal_source_macro_f1_delta_strictly_less_than": float(-primary_range),
            "inconclusive_closed_interval": [float(-primary_range), float(primary_range)],
            "maximum_major_recall_drop": 0.05,
            "maximum_destroyed_recall_drop": 0.05,
            "minimum_nonnegative_source_count_for_strong_improvement": 3,
        },
        "strong_improvement_requires": config["baseline_variability"]["strong_improvement_requires"],
        "large_deterioration_reject_requires": config["baseline_variability"]["large_deterioration_reject_requires"],
        "otherwise": config["baseline_variability"]["otherwise"],
        "candidate_results_used": False,
    }


def bounds_from_master(row: Mapping[str, str]) -> Bounds:
    return Bounds(int(row["crop_min_x"]), int(row["crop_min_y"]), int(row["crop_max_x"]), int(row["crop_max_y"]))


def points_from_master(row: Mapping[str, str]) -> tuple[tuple[float, float], ...]:
    return tuple(tuple(float(value) for value in point) for point in json.loads(row["polygon_json"]))


def expanded_bounds(bounds: Bounds, fraction: float, width: int, height: int) -> Bounds:
    requested = Bounds(
        bounds.min_x - int(math.ceil(bounds.width * fraction)),
        bounds.min_y - int(math.ceil(bounds.height * fraction)),
        bounds.max_x + int(math.ceil(bounds.width * fraction)),
        bounds.max_y + int(math.ceil(bounds.height * fraction)),
    )
    result = clip_bounds(requested, width, height)
    require(result is not None, "Expanded bounds left the raster")
    return result


def local_points(points: Sequence[tuple[float, float]], bounds: Bounds, size: int) -> np.ndarray:
    side = max(bounds.width, bounds.height)
    output_width = max(1, int(round(size * bounds.width / side)))
    output_height = max(1, int(round(size * bounds.height / side)))
    offset_x = (size - output_width) // 2
    offset_y = (size - output_height) // 2
    return np.asarray(
        [
            (
                offset_x + (x - bounds.min_x) * output_width / bounds.width,
                offset_y + (y - bounds.min_y) * output_height / bounds.height,
            )
            for x, y in points
        ],
        dtype=np.float64,
    )


def polygon_mask(points: np.ndarray, size: int) -> np.ndarray:
    image = Image.new("L", (size, size), 0)
    ImageDraw.Draw(image).polygon([tuple(point) for point in points], fill=1)
    return np.asarray(image, dtype=bool)


def render_validity(source: rasterio.io.DatasetReader, bounds: Bounds, size: int) -> np.ndarray:
    side = max(bounds.width, bounds.height)
    output_width = max(1, int(round(size * bounds.width / side)))
    output_height = max(1, int(round(size * bounds.height / side)))
    alpha = source.read(
        alpha_band_index(source),
        window=bounds.window(),
        out_shape=(output_height, output_width),
        resampling=Resampling.nearest,
    )
    canvas = np.zeros((size, size), dtype=bool)
    offset_x = (size - output_width) // 2
    offset_y = (size - output_height) // 2
    canvas[offset_y : offset_y + output_height, offset_x : offset_x + output_width] = alpha > 0
    return canvas


def source_inventory(
    config: Mapping[str, Any], data_root: Path, effective_rows: Sequence[Mapping[str, str]]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    master = json.loads(project_path(config["dataset"]["master_manifest_config"]).read_text(encoding="utf-8"))
    source_counts = Counter(row["source_file"] for row in effective_rows)
    alignment_root = data_root / "train/annotations/UAS/building_alignment_adjustments"
    inventory: list[dict[str, Any]] = []
    for spec in master["sources"]:
        path = data_root / spec["imagery_path"]
        require(path.is_file(), f"Missing approved RGB source: {spec['orthomosaic']}")
        require(
            path.stat().st_size == int(spec["imagery_size_bytes"]),
            f"RGB source size changed: {spec['orthomosaic']}",
        )
        with rasterio.open(path) as source:
            gsd_x_m, gsd_y_m = map(abs, source.res)
            inventory.append(
                {
                    "source_file": spec["orthomosaic"],
                    "event": spec["event"],
                    "effective_buildings": source_counts[spec["orthomosaic"]],
                    "rgb_present": True,
                    "rgb_size_bytes": path.stat().st_size,
                    "crs": str(source.crs),
                    "crs_projected": bool(source.crs and source.crs.is_projected),
                    "gsd_x_cm_per_pixel": gsd_x_m * 100.0,
                    "gsd_y_cm_per_pixel": gsd_y_m * 100.0,
                    "square_pixels": math.isclose(gsd_x_m, gsd_y_m, rel_tol=0.0, abs_tol=1e-12),
                    "bands": source.count,
                    "alpha_band": alpha_band_index(source),
                    "alignment_file_present": (alignment_root / f"{spec['orthomosaic']}.json").is_file(),
                }
            )
    dsm_files = sorted(
        path
        for path in data_root.rglob("*")
        if path.is_file()
        and path.suffix.casefold() in {".tif", ".tiff"}
        and "dsm" in path.as_posix().casefold()
    )
    matched_dsm = {
        row["source_file"]: [
            path.name for path in dsm_files if Path(row["source_file"]).stem.casefold() in path.name.casefold()
        ]
        for row in inventory
    }
    summary = {
        "rgb_sources_present": sum(bool(row["rgb_present"]) for row in inventory),
        "rgb_sources_expected": 5,
        "alignment_sources_present": sum(bool(row["alignment_file_present"]) for row in inventory),
        "alignment_effective_buildings": sum(
            row["effective_buildings"] for row in inventory if row["alignment_file_present"]
        ),
        "alignment_effective_fraction": sum(
            row["effective_buildings"] for row in inventory if row["alignment_file_present"]
        )
        / len(effective_rows),
        "minimum_gsd_cm_per_pixel": min(row["gsd_x_cm_per_pixel"] for row in inventory),
        "maximum_gsd_cm_per_pixel": max(row["gsd_x_cm_per_pixel"] for row in inventory),
        "registered_gsd_augmentation_range_cm_per_pixel": [2.0, 6.0],
        "sources_outside_registered_gsd_augmentation_range": [
            row["source_file"] for row in inventory if not 2.0 <= row["gsd_x_cm_per_pixel"] <= 6.0
        ],
        "local_dsm_file_count": len(dsm_files),
        "local_dsm_filenames": [path.name for path in dsm_files],
        "matched_dsm_by_source": matched_dsm,
        "matched_rgb_sources_with_dsm": sum(bool(paths) for paths in matched_dsm.values()),
        "external_access_performed": False,
        "source_pixels_read_for_inventory": False,
    }
    return inventory, summary


def train_rgb_statistics(config: Mapping[str, Any], rows: Sequence[Mapping[str, str]]) -> dict[str, Any]:
    root = project_path(config["dataset"]["materialized_manifest"]).parent
    channel_sum = np.zeros(3, dtype=np.float64)
    channel_square_sum = np.zeros(3, dtype=np.float64)
    pixel_count = 0
    by_source: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"sum": np.zeros(3, dtype=np.float64), "square_sum": np.zeros(3, dtype=np.float64), "count": 0}
    )
    for row in rows:
        if row["future_split"] != "TRAIN":
            continue
        image = np.asarray(Image.open(root / row["image_path"]).convert("RGB"), dtype=np.float64) / 255.0
        validity = np.asarray(Image.open(root / row["validity_path"]).convert("L")) > 0
        pixels = image[validity]
        require(len(pixels) > 0, f"No valid TRAIN pixels: {row['sample_id']}")
        channel_sum += pixels.sum(axis=0)
        channel_square_sum += np.square(pixels).sum(axis=0)
        pixel_count += len(pixels)
        source = by_source[row["source_file"]]
        source["sum"] += pixels.sum(axis=0)
        source["square_sum"] += np.square(pixels).sum(axis=0)
        source["count"] += len(pixels)

    def finish(total: np.ndarray, squares: np.ndarray, count: int) -> dict[str, Any]:
        mean = total / count
        variance = np.maximum(squares / count - np.square(mean), 0.0)
        return {"valid_pixel_count": count, "mean_rgb_0_1": mean.tolist(), "std_rgb_0_1": np.sqrt(variance).tolist()}

    return {
        "scope": "TRAIN only; alpha-valid and non-padding rendered pixels",
        "train_samples": sum(row["future_split"] == "TRAIN" for row in rows),
        "all_train": finish(channel_sum, channel_square_sum, pixel_count),
        "by_source": {
            name: finish(values["sum"], values["square_sum"], values["count"])
            for name, values in sorted(by_source.items())
        },
        "validation_pixels_used": 0,
        "final_event_pixels_used": 0,
    }


def dark_rgb_audit(
    data_root: Path,
    config: Mapping[str, Any],
    rows: Sequence[Mapping[str, str]],
    master_rows: Mapping[str, Mapping[str, str]],
) -> dict[str, Any]:
    master = json.loads(project_path(config["dataset"]["master_manifest_config"]).read_text(encoding="utf-8"))
    specs = {spec["orthomosaic"]: spec for spec in master["sources"]}
    grouped: dict[str, list[Mapping[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["source_file"]].append(row)
    records = []
    for source_name, source_rows in sorted(grouped.items()):
        with rasterio.open(data_root / specs[source_name]["imagery_path"]) as source:
            alpha_index = alpha_band_index(source)
            for row in source_rows:
                bounds = bounds_from_master(master_rows[row["sample_id"]])
                rgb = source.read([1, 2, 3], window=bounds.window()).transpose(1, 2, 0)
                alpha = source.read(alpha_index, window=bounds.window())
                rgb = np.asarray(rgb, dtype=np.uint8)
                rgb[alpha == 0] = 0
                dark_fraction = float(np.all(rgb <= 10, axis=2).mean())
                records.append(
                    {
                        "sample_id": row["sample_id"],
                        "future_split": row["future_split"],
                        "source_file": source_name,
                        "label": row["label"],
                        "dark_fraction": dark_fraction,
                        "excluded": dark_fraction > 0.35,
                    }
                )
    excluded = [row for row in records if row["excluded"]]
    by_role = Counter(row["future_split"] for row in excluded)
    by_label = Counter(row["label"] for row in excluded)
    by_source = Counter(row["source_file"] for row in excluded)
    return {
        "definition": "all RGB channels <=10 after UAV-P01 black fill; exclude when original crop fraction >0.35",
        "audited_samples": len(records),
        "excluded_samples": len(excluded),
        "excluded_fraction": len(excluded) / len(records),
        "excluded_by_role": dict(sorted(by_role.items())),
        "excluded_by_label": dict(sorted(by_label.items())),
        "excluded_by_source": dict(sorted(by_source.items())),
        "minimum_dark_fraction": min(row["dark_fraction"] for row in records),
        "median_dark_fraction": float(np.median([row["dark_fraction"] for row in records])),
        "maximum_dark_fraction": max(row["dark_fraction"] for row in records),
        "evaluation_protocol_frozen": bool(
            config.get("approved_pretraining_decisions", {})
            .get("UAV-P00", {})
            .get("filter_train_and_validation", False)
        ),
        "evaluation_protocol": config.get("approved_pretraining_decisions", {}).get("UAV-P00", {}),
        "training_started": False,
        "final_event_reads": 0,
    }


def yolo_processor_equivalence() -> dict[str, Any]:
    package_file = _platform.protocol_packages(ROOT) / "ultralytics/models/yolo/detect/train.py"
    require(package_file.is_file(), "Pinned local Ultralytics trainer source is missing")
    text = package_file.read_text(encoding="utf-8")
    exact_line = 'batch["img"] = batch["img"].float() / 255'
    require(exact_line in text, "Pinned YOLO processor no longer matches RGB/255")
    return {
        "status": "EXACT_EQUIVALENCE",
        "pinned_version": "8.4.104",
        "local_source_file_sha256": sha256_file(package_file),
        "verified_operation": exact_line,
        "imagenet_mean_std_applied": False,
        "canonical_run_id": "Y8-UAV-B00",
    }


def equivalence_audit(config: Mapping[str, Any]) -> dict[str, Any]:
    phase10 = json.loads(project_path("configs/yolov8_uav_phase10.json").read_text(encoding="utf-8"))
    margin = phase10["variants"]["margin_10"]
    margin_run = phase10["full_screen_runs"]["margin_10"]
    margin_summary = json.loads(project_path(margin_run["dataset_summary"]).read_text(encoding="utf-8"))
    require(margin["geometry"] == "original_polygon_margin_10pct", "M10 geometry changed")
    require(float(margin["context_margin_fraction"]) == 0.1, "M10 fraction changed")
    require(margin_summary["counts"] == {"train": 2270, "validation": 972, "total": 3242}, "M10 counts changed")
    return {
        "Y8-UAV-M10": {
            "status": "EXACT_EQUIVALENCE",
            "logical_aliases": ["Y8-UAV-P04-M10", "Y8-UAV-P05-B10"],
            "geometry": margin["geometry"],
            "context_margin_fraction": margin["context_margin_fraction"],
            "materialized_manifest_sha256": margin_run["expected_materialized_manifest_sha256"],
            "effective_assignment_sha256": config["dataset"]["expected_effective_assignment_sha256"],
            "scientific_runs_reused": [17, 29, 43],
        },
        "Y8-UAV-B00": {
            "status": "EXACT_CONTROL_REUSE",
            "logical_aliases": ["Y8-UAV-P07-DIRECT", "Y8-UAV-P08-RGB255", "Y8-UAV-P09-UNCHANGED"],
            "materialized_manifest_sha256": config["dataset"]["expected_materialized_manifest_sha256"],
            "scientific_runs_reused": [17, 29, 43],
        },
        "Y8-UAV-P08-YOLOPROCESSOR": yolo_processor_equivalence(),
        "Y8-UAV-R160": {
            "status": "EXISTING_RESULT_CARRIED_FORWARD",
            "scientific_runs_reused": [17, 29, 43],
            "decision": "NEEDS FULL DATA",
            "does_not_replace_registered_p06_sizes": True,
        },
    }


def cost_estimates(matrix: list[dict[str, Any]], variability: Mapping[str, Any]) -> dict[str, Any]:
    b00_times = [
        52.39170807916671,
        72.98557526804991,
        49.262124825000015,
    ]
    r160_internal = 105.90414745068325
    r160_external = 120.16666666666667
    overhead_ratio = r160_external / r160_internal
    estimate_96 = max(b00_times) * overhead_ratio
    corrected_phase10_r256 = 110.46357572899797 * (125.7345 / 56.779076103997795)
    estimates = {
        96: estimate_96,
        160: 120.16666666666667,
        256: corrected_phase10_r256,
        384: corrected_phase10_r256 * (384 / 256) ** 2,
        512: corrected_phase10_r256 * (512 / 256) ** 2,
        768: corrected_phase10_r256 * (768 / 256) ** 2,
    }

    def size_for(row: Mapping[str, Any]) -> int | None:
        logical_id = str(row["logical_id"])
        for size in (256, 384, 512, 768):
            if logical_id == f"Y8-UAV-P06-R{size}":
                return size
        if logical_id == "Y8-UAV-R160":
            return 160
        if logical_id in {"Y8-UAV-P06-R1024-AUDIT", "Y8-UAV-P06-RSAFE-AREA", "Y8-UAV-P06-RSAFE-STRETCH"}:
            return None
        if row["mode"] in {
            "additional_modality",
            "additional_modality_architecture",
            "matched_subset_control",
            "cross_event_confirmation",
            "audit_only",
            "conditional_followup",
            "control",
            "equivalent_control",
            "existing_result",
        }:
            return None
        if logical_id == "Y8-UAV-P07-MULTISCALE":
            return 768
        return 96

    for row in matrix:
        size = size_for(row)
        if size is None:
            continue
        minutes = estimates[size]
        row["projected_minutes"] = round(minutes, 2)
        if minutes > 240.0:
            row["cost_gate"] = "BLOCKED_PROJECTED_OVER_FOUR_HOURS"
            if "BLOCKED_" not in row["audited_preparation_state"]:
                row["audited_preparation_state"] = "BLOCKED_PROJECTED_OVER_FOUR_HOURS"
        elif minutes >= 60.0:
            row["cost_gate"] = "REQUIRES_SEPARATE_TIME_APPROVAL"
        else:
            row["cost_gate"] = "WITHIN_TARGET"
    return {
        "method": "conservative reuse of completed B00/R160 wall-clock evidence; no timing-epoch metrics were viewed",
        "b00_completed_training_minutes": b00_times,
        "r160_internal_minutes": r160_internal,
        "r160_external_minutes": r160_external,
        "external_to_internal_wall_clock_ratio": overhead_ratio,
        "generic_96px_projected_minutes": estimate_96,
        "projected_minutes_by_input_size": {str(key): value for key, value in estimates.items()},
        "model_training_performed": False,
        "candidate_metrics_used": False,
    }


def gate_passes(values: Mapping[str, Any], thresholds: Mapping[str, Any]) -> bool:
    return bool(
        values["fraction_retaining_at_least_90pct"]
        >= thresholds["population_fraction_retaining_at_least_90pct"]
        and values["major_fraction_retaining_at_least_90pct"]
        >= thresholds["major_fraction_retaining_at_least_90pct"]
        and values["destroyed_fraction_retaining_at_least_90pct"]
        >= thresholds["destroyed_fraction_retaining_at_least_90pct"]
        and values["minimum_retention"]
        >= thresholds["minimum_any_building_retention"]
    )


def apply_dynamic_states(
    config: Mapping[str, Any],
    matrix: list[dict[str, Any]],
    inventory: Mapping[str, Any],
    dark: Mapping[str, Any],
    geometry: Mapping[str, Any],
) -> None:
    by_id = {row["logical_id"]: row for row in matrix}
    for logical_id in ("Y8-UAV-P04-M10", "Y8-UAV-P05-B10", "Y8-UAV-P08-YOLOPROCESSOR"):
        by_id[logical_id]["audited_preparation_state"] = "REUSE_EXACT_EQUIVALENCE_PASSED"
    decisions = config.get("approved_pretraining_decisions", {})
    p07_approved = decisions.get("UAV-P07", {}).get("registered_train_gsd_augmentation_cm_per_pixel") == [2.0, 6.0]
    if inventory["sources_outside_registered_gsd_augmentation_range"] and not p07_approved:
        by_id["Y8-UAV-P07-GSDAUG02-06"]["audited_preparation_state"] = "NEEDS_MIGUEL_RANGE_DECISION"
    if inventory["matched_rgb_sources_with_dsm"] == 0:
        for logical_id in ("Y8-UAV-M01-RGB", "Y8-UAV-M01-H", "Y8-UAV-M01-S", "Y8-UAV-M01-HS", "Y8-UAV-M01-DUAL"):
            by_id[logical_id]["audited_preparation_state"] = "BLOCKED_NO_LOCAL_MATCHED_DSM"
    p00_decision = decisions.get("UAV-P00", {})
    p00_approved = p00_decision.get("filter_train_and_validation", False)
    p00_deferred = p00_decision.get("phase11_priority_status") == "DEFERRED_BY_OWNER_PRIORITY"
    by_id["Y8-UAV-P00-DARK35"]["audited_preparation_state"] = (
        "DEFERRED_BY_OWNER_PRIORITY_NOT_IN_ACTIVE_PHASE11_QUEUE"
        if p00_deferred
        else "APPROVED_FILTER_PROTOCOL_REQUIRES_VISUAL_AND_COST_GATE"
        if dark["excluded_samples"] > 0 and p00_approved
        else "NEEDS_MIGUEL_EVALUATION_POPULATION_DECISION"
        if dark["excluded_samples"] > 0
        else "REJECT_NO_EFFECT_ON_FROZEN_POPULATION"
    )
    thresholds = geometry["gate_thresholds"]
    for logical_id, key in (
        ("Y8-UAV-A03-T02", "0.02"),
        ("Y8-UAV-A03-T05", "0.05"),
        ("Y8-UAV-A03-T10", "0.10"),
    ):
        row = by_id[logical_id]
        if gate_passes(geometry["translation_source_window"][key], thresholds):
            row["audited_preparation_state"] = "GEOMETRY_GATE_PASS_REQUIRES_TIME_APPROVAL"
        else:
            row["audited_preparation_state"] = "REJECT_GEOMETRY_GATE"
            row["result_decision"] = "REJECT"
    for logical_id, key in (
        ("Y8-UAV-A04-Z05", "1.05"),
        ("Y8-UAV-A04-Z10", "1.10"),
        ("Y8-UAV-A04-Z20", "1.20"),
    ):
        row = by_id[logical_id]
        if gate_passes(geometry["centered_zoom_in_extreme"][key], thresholds):
            row["audited_preparation_state"] = "GEOMETRY_GATE_PASS_REQUIRES_TIME_APPROVAL"
        else:
            row["audited_preparation_state"] = "REJECT_GEOMETRY_GATE"
            row["result_decision"] = "REJECT"
    for logical_id, key in (
        ("Y8-UAV-A01-ROT15", "15"),
        ("Y8-UAV-A01-ROT40", "40"),
    ):
        row = by_id[logical_id]
        if geometry["continuous_rotation"][key]["decision"] == "PASS_TO_TRAINING_COST_GATE":
            row["audited_preparation_state"] = "GEOMETRY_GATE_PASS_REQUIRES_TIME_APPROVAL"
        else:
            row["audited_preparation_state"] = "REJECT_GEOMETRY_GATE"
            row["result_decision"] = "REJECT"


def select_visual_rows(rows: Sequence[Mapping[str, str]]) -> list[Mapping[str, str]]:
    grouped: dict[tuple[str, str], list[Mapping[str, str]]] = defaultdict(list)
    for row in rows:
        if row["future_split"] == "TRAIN":
            grouped[(row["source_file"], row["class_id"])].append(row)
    require(len(grouped) == 19, "Expected 19 available TRAIN source/class cells")
    selected = [sorted(grouped[key], key=lambda row: row["sample_id"])[0] for key in sorted(grouped)]
    selected_ids = {row["sample_id"] for row in selected}
    extra = sorted(
        (
            row
            for row in rows
            if row["future_split"] == "TRAIN"
            and row["label"] == "destroyed"
            and row["sample_id"] not in selected_ids
        ),
        key=lambda row: row["sample_id"],
    )
    require(bool(extra), "No extra destroyed TRAIN sample exists")
    return [*selected, extra[0]]


def overlay_tile(
    image: np.ndarray, points: np.ndarray | None, class_id: int, caption: str, size: int = 112
) -> Image.Image:
    base = Image.fromarray(image, mode="RGB").resize((size, size), PIL_BILINEAR).convert("RGBA")
    if points is not None:
        overlay = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        scaled = [(float(x) * size / image.shape[1], float(y) * size / image.shape[0]) for x, y in points]
        color = CLASS_COLORS[class_id]
        draw.polygon(scaled, fill=(*color, 42), outline=(*color, 255), width=2)
        base = Image.alpha_composite(base, overlay)
    tile = Image.new("RGB", (size, size + 24), "white")
    tile.paste(base.convert("RGB"), (0, 0))
    ImageDraw.Draw(tile).text((3, size + 4), caption[:28], fill="black", font=ImageFont.load_default())
    return tile


def blocked_tile(caption: str, size: int = 112) -> Image.Image:
    tile = Image.new("RGB", (size, size + 24), (238, 238, 238))
    draw = ImageDraw.Draw(tile)
    draw.multiline_text((8, 35), "NOT FROZEN\n" + caption, fill=(90, 90, 90), font=ImageFont.load_default(), spacing=4)
    return tile


def contact_sheet(
    title: str,
    columns: Sequence[str],
    row_labels: Sequence[str],
    tiles: Sequence[Sequence[Image.Image]],
    path: Path,
) -> None:
    require(len(row_labels) == len(tiles), "Visual row labels changed")
    tile_width, tile_height = tiles[0][0].size
    label_width = 190
    header_height = 58
    canvas = Image.new(
        "RGB", (label_width + tile_width * len(columns), header_height + tile_height * len(tiles)), "white"
    )
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((8, 8), title, fill="black", font=font)
    for index, column in enumerate(columns):
        draw.text((label_width + index * tile_width + 3, 36), column[:20], fill="black", font=font)
    for row_index, (label, row_tiles) in enumerate(zip(row_labels, tiles)):
        top = header_height + row_index * tile_height
        draw.multiline_text((5, top + 36), label, fill="black", font=font, spacing=3)
        for column_index, tile in enumerate(row_tiles):
            canvas.paste(tile, (label_width + column_index * tile_width, top))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def transformed_photometric(image: np.ndarray, valid: np.ndarray, stages: int) -> np.ndarray:
    result = image.astype(np.float32) / 255.0
    if stages >= 1:
        result *= 1.1
    if stages >= 2:
        luminance = 0.299 * result[..., 0] + 0.587 * result[..., 1] + 0.114 * result[..., 2]
        center = float(luminance[valid].mean())
        result = center + 1.1 * (result - center)
    if stages >= 3:
        result = np.power(np.clip(result, 0.0, 1.0), 1.1)
    if stages >= 4:
        gray = (0.299 * result[..., 0] + 0.587 * result[..., 1] + 0.114 * result[..., 2])[..., None]
        result = gray + 1.1 * (result - gray)
    output = np.rint(np.clip(result, 0.0, 1.0) * 255).astype(np.uint8)
    output[~valid] = 0
    return output


def centered_scaled_bounds(bounds: Bounds, zoom: float, width: int, height: int) -> Bounds:
    new_width = max(1, int(round(bounds.width / zoom)))
    new_height = max(1, int(round(bounds.height / zoom)))
    center_x = (bounds.min_x + bounds.max_x) / 2.0
    center_y = (bounds.min_y + bounds.max_y) / 2.0
    requested = Bounds(
        int(round(center_x - (new_width - 1) / 2.0)),
        int(round(center_y - (new_height - 1) / 2.0)),
        int(round(center_x - (new_width - 1) / 2.0)) + new_width - 1,
        int(round(center_y - (new_height - 1) / 2.0)) + new_height - 1,
    )
    result = clip_bounds(requested, width, height)
    require(result is not None, "Zoom bounds left the raster")
    return result


def _append_orientation_tiles(family_tiles, base, local, class_id):
    """Append reference, symmetry and rotation panels for the A01 visual audit."""
    hflip = np.fliplr(base).copy()
    hpoints = local.copy()
    hpoints[:, 0] = 96 - hpoints[:, 0]
    d8 = np.rot90(np.fliplr(base), 1).copy()
    dpoints = hpoints.copy()
    x = dpoints[:, 0].copy()
    dpoints[:, 0] = dpoints[:, 1]
    dpoints[:, 1] = 96 - x
    rot15 = np.asarray(
        Image.fromarray(base).rotate(15, resample=PIL_BILINEAR, fillcolor=(0, 0, 0)), dtype=np.uint8
    )
    rot40 = np.asarray(
        Image.fromarray(base).rotate(40, resample=PIL_BILINEAR, fillcolor=(0, 0, 0)), dtype=np.uint8
    )
    family_tiles["A01"].append(
        [
            overlay_tile(base, local, class_id, "none"),
            overlay_tile(hflip, hpoints, class_id, "H flip"),
            overlay_tile(d8, dpoints, class_id, "D8 example"),
            overlay_tile(rot15, None, class_id, "+15deg audit"),
            overlay_tile(rot40, None, class_id, "+40deg audit"),
        ]
    )


def _render_evidence_tiles(
    *,
    rows_by_source, data_root, specs, selected, master_rows, ordered, family_tiles,
    all_adjustments, train_stats, gsd,
):
    """Assemble visual checks for the selected samples across treatment families."""
    with ExitStack() as stack:
        sources = {
            name: stack.enter_context(rasterio.open(data_root / specs[name]["imagery_path"]))
            for name in rows_by_source
        }
        for row in selected:
            source = sources[row["source_file"]]
            master = master_rows[row["sample_id"]]
            bounds = bounds_from_master(master)
            points = points_from_master(master)
            class_id = int(row["class_id"])
            base = render_crop(source, bounds, 96)
            valid = render_validity(source, bounds, 96)
            local = local_points(points, bounds, 96)
            mask = polygon_mask(local, 96)
            ordered[row["sample_id"]] = {"base": base, "valid": valid, "local": local, "class_id": class_id}

            raw_rgb = source.read([1, 2, 3], window=bounds.window()).transpose(1, 2, 0)
            raw_alpha = source.read(alpha_band_index(source), window=bounds.window())
            raw_rgb = np.asarray(raw_rgb, dtype=np.uint8)
            raw_rgb[raw_alpha == 0] = 0
            dark_fraction = float(np.all(raw_rgb <= 10, axis=2).mean())
            dark_visual = base.copy()
            dark_pixels = np.all(dark_visual <= 10, axis=2) & valid
            dark_visual[dark_pixels] = np.asarray([220, 30, 30], dtype=np.uint8)
            auto = np.asarray(ImageOps.autocontrast(Image.fromarray(base)), dtype=np.uint8)
            auto[~valid] = 0
            median = np.asarray(Image.fromarray(base).filter(ImageFilter.MedianFilter(3)), dtype=np.uint8)
            median[~valid] = 0
            family_tiles["P00_P02_P03"].append(
                [
                    overlay_tile(base, local, class_id, "B00"),
                    overlay_tile(dark_visual, local, class_id, f"dark={dark_fraction:.1%}"),
                    overlay_tile(auto, local, class_id, "autocontrast"),
                    overlay_tile(median, local, class_id, "median 3x3"),
                ]
            )

            p04_row = [overlay_tile(base, local, class_id, "0%")]
            masked = base.copy()
            masked[~mask] = 0
            p04_row.append(overlay_tile(masked, local, class_id, "masked"))
            for fraction in (0.05, 0.10, 0.125, 0.15, 0.175, 0.20, 0.25, 0.35, 0.50):
                candidate_bounds = expanded_bounds(bounds, fraction, source.width, source.height)
                candidate = render_crop(source, candidate_bounds, 96)
                candidate_points = local_points(points, candidate_bounds, 96)
                p04_row.append(overlay_tile(candidate, candidate_points, class_id, f"+{fraction:.1%}"))
            family_tiles["P04"].append(p04_row)

            p05_row = [overlay_tile(base, local, class_id, "unchanged")]
            if row["source_file"] in all_adjustments:
                adjustment, _distance, _direct = choose_nearest_adjustment(points, all_adjustments[row["source_file"]])
                corrected = translate_polygon(points, adjustment.dx, adjustment.dy)
                corrected_bounds = Bounds(
                    math.floor(min(point[0] for point in corrected)),
                    math.floor(min(point[1] for point in corrected)),
                    math.ceil(max(point[0] for point in corrected)),
                    math.ceil(max(point[1] for point in corrected)),
                )
                corrected_bounds = clip_bounds(corrected_bounds, source.width, source.height)
                require(corrected_bounds is not None, "Corrected visual bounds left the raster")
                oracle = render_crop(source, corrected_bounds, 96)
                p05_row.append(overlay_tile(oracle, local_points(corrected, corrected_bounds, 96), class_id, "Oracle"))
            else:
                p05_row.append(blocked_tile("Oracle unavailable"))
            margin10 = expanded_bounds(bounds, 0.10, source.width, source.height)
            p05_row.append(
                overlay_tile(
                    render_crop(source, margin10, 96), local_points(points, margin10, 96), class_id, "+10% = M10"
                )
            )
            p05_row.append(overlay_tile(masked, local, class_id, "black exterior"))
            mean_exterior = base.copy()
            mean_rgb = np.rint(np.asarray(train_stats["all_train"]["mean_rgb_0_1"]) * 255).astype(np.uint8)
            mean_exterior[np.logical_and(~mask, valid)] = mean_rgb
            mean_exterior[~valid] = 0
            p05_row.append(overlay_tile(mean_exterior, local, class_id, "TRAIN mean"))
            p05_row.extend([blocked_tile("blur strength"), blocked_tile("attenuation")])
            family_tiles["P05_P09"].append(p05_row)

            resolution_row = []
            for size in (96, 256, 384, 512, 768, 1024):
                candidate = render_crop(source, bounds, size)
                resolution_row.append(
                    overlay_tile(candidate, local_points(points, bounds, size), class_id, f"{size}px")
                )
            resolution_row.append(overlay_tile(base, local, class_id, f"direct {gsd[row['source_file']]:.2f}cm"))
            resolution_row.extend([blocked_tile("3cm renderer"), blocked_tile("2cm renderer")])
            family_tiles["P06_P07"].append(resolution_row)

            _append_orientation_tiles(family_tiles, base, local, class_id)
            family_tiles["A02"].append(
                [overlay_tile(base, local, class_id, "none")]
                + [
                    overlay_tile(transformed_photometric(base, valid, stage), local, class_id, f"stage {stage}")
                    for stage in range(1, 5)
                ]
            )

            a03_row = [overlay_tile(base, local, class_id, "none")]
            for fraction in (0.02, 0.05, 0.10):
                dx = int(round(bounds.width * fraction))
                dy = int(round(bounds.height * fraction))
                shifted = Bounds(bounds.min_x + dx, bounds.min_y + dy, bounds.max_x + dx, bounds.max_y + dy)
                shifted = clip_bounds(shifted, source.width, source.height)
                require(shifted is not None, "Shifted visual bounds left the raster")
                a03_row.append(
                    overlay_tile(
                        render_crop(source, shifted, 96),
                        local_points(points, shifted, 96),
                        class_id,
                        f"+{fraction:.0%} source",
                    )
                )
            a03_row.extend([blocked_tile("crop90 sampling"), blocked_tile("crop80 sampling")])
            family_tiles["A03"].append(a03_row)

            a04_row = [overlay_tile(base, local, class_id, "none")]
            for zoom in (1.05, 1.10, 1.20):
                zoom_bounds = centered_scaled_bounds(bounds, zoom, source.width, source.height)
                a04_row.append(
                    overlay_tile(
                        render_crop(source, zoom_bounds, 96),
                        local_points(points, zoom_bounds, 96),
                        class_id,
                        f"zoom {zoom:.2f}",
                    )
                )
            low = Image.fromarray(base).resize((72, 72), PIL_BILINEAR).resize((96, 96), PIL_BILINEAR)
            degraded = np.asarray(low, dtype=np.uint8)
            degraded[~valid] = 0
            a04_row.append(overlay_tile(degraded, local, class_id, "degrade 0.75"))
            a04_row.append(blocked_tile("combined conditional"))
            family_tiles["A04"].append(a04_row)


def create_visual_evidence(
    config: Mapping[str, Any],
    data_root: Path,
    rows: Sequence[Mapping[str, str]],
    master_rows: Mapping[str, Mapping[str, str]],
    source_rows: Sequence[Mapping[str, Any]],
    train_stats: Mapping[str, Any],
    output_root: Path,
) -> dict[str, Any]:
    selected = select_visual_rows(rows)
    selected_ids = [row["sample_id"] for row in selected]
    master_config = json.loads(
        project_path(config["dataset"]["master_manifest_config"]).read_text(encoding="utf-8")
    )
    specs = {spec["orthomosaic"]: spec for spec in master_config["sources"]}
    gsd = {row["source_file"]: float(row["gsd_x_cm_per_pixel"]) for row in source_rows}
    all_adjustments, _alignment_metadata = load_and_validate_adjustments(data_root)
    rows_by_source: dict[str, list[Mapping[str, str]]] = defaultdict(list)
    for row in selected:
        rows_by_source[row["source_file"]].append(row)
    row_labels = [f"{row['source_file'][:21]}\n{row['label']}\n{row['sample_id'][:8]}" for row in selected]
    visual_paths: list[str] = []
    family_tiles: dict[str, list[list[Image.Image]]] = {
        "P00_P02_P03": [],
        "P04": [],
        "P05_P09": [],
        "P06_P07": [],
        "A01": [],
        "A02": [],
        "A03": [],
        "A04": [],
    }
    ordered: dict[str, dict[str, Any]] = {}
    _render_evidence_tiles(
        rows_by_source=rows_by_source,
        data_root=data_root,
        specs=specs,
        selected=selected,
        master_rows=master_rows,
        ordered=ordered,
        family_tiles=family_tiles,
        all_adjustments=all_adjustments,
        train_stats=train_stats,
        gsd=gsd,
    )

    definitions = {
        "P00_P02_P03": (
            "UAV-P00/P02/P03 - same 20 TRAIN buildings",
            ["B00", "dark overlay", "auto-contrast", "median 3x3"],
        ),
        "P04": (
            "UAV-P04 - same 20 TRAIN buildings",
            ["0%", "masked", "+5", "+10", "+12.5", "+15", "+17.5", "+20", "+25", "+35", "+50"],
        ),
        "P05_P09": (
            "UAV-P05/P09 - same 20 TRAIN buildings",
            ["unchanged", "Oracle", "+10", "black", "TRAIN mean", "blur pending", "atten. pending"],
        ),
        "P06_P07": (
            "UAV-P06/P07 - same 20 TRAIN buildings",
            ["96", "256", "384", "512", "768", "1024 audit", "direct", "3cm pending", "2cm pending"],
        ),
        "A01": ("UAV-A01 - same 20 TRAIN buildings", ["none", "H flip", "D8", "+15 audit", "+40 audit"]),
        "A02": (
            "UAV-A02 cumulative positive extremes - same 20 TRAIN buildings",
            ["none", "brightness", "+contrast", "+gamma", "+saturation"],
        ),
        "A03": (
            "UAV-A03 source-window movement - same 20 TRAIN buildings",
            ["none", "+2%", "+5%", "+10%", "crop90 pending", "crop80 pending"],
        ),
        "A04": (
            "UAV-A04 centered zoom/degradation - same 20 TRAIN buildings",
            ["none", "zoom 1.05", "zoom 1.10", "zoom 1.20", "degrade", "combined pending"],
        ),
    }
    for key, (title, columns) in definitions.items():
        path = output_root / "visuals" / f"{key}.png"
        contact_sheet(title, columns, row_labels, family_tiles[key], path)
        visual_paths.append(path.relative_to(ROOT).as_posix())
    write_csv(
        output_root / "common_visual_samples.csv",
        [
            {
                "sample_id": row["sample_id"],
                "source_file": row["source_file"],
                "event": row["event"],
                "label": row["label"],
                "future_split": row["future_split"],
            }
            for row in selected
        ],
    )
    return {
        "status": "PARTIAL_PASS_WITH_EXPLICIT_BLOCKS",
        "sample_count": len(selected),
        "sample_ids": selected_ids,
        "same_samples_across_ready_families": True,
        "selection_role": "TRAIN only",
        "missing_train_cell": "Hurricane Idalia / destroyed",
        "artifacts": visual_paths,
        "blocked_visual_definitions": [
            "UAV-P07 exact 2 cm and 3 cm two-stage renderer",
            "UAV-M01 because no local matched DSM exists",
        ],
        "approved_parameter_visuals": [
            "outputs/local_context/yolov8_uav_phase11_registry/parameter_proposal_visuals/P09_parameter_grid.png",
            "outputs/local_context/yolov8_uav_phase11_registry/parameter_proposal_visuals/A03_crop_geometry_proposals.png",
            "outputs/local_context/yolov8_uav_phase11_registry/parameter_proposal_visuals/A05_shadow_proposals.png",
        ],
        "final_event_samples": 0,
    }


def baseline_building_mask(master: Mapping[str, str]) -> np.ndarray:
    bounds = bounds_from_master(master)
    points = points_from_master(master)
    side = max(bounds.width, bounds.height)
    width = max(1, int(round(96 * bounds.width / side)))
    height = max(1, int(round(96 * bounds.height / side)))
    offset_x = (96 - width) // 2
    offset_y = (96 - height) // 2
    x_denominator = max(1, bounds.width - 1)
    y_denominator = max(1, bounds.height - 1)
    local = [
        (
            offset_x + (x - bounds.min_x) * max(0, width - 1) / x_denominator,
            offset_y + (y - bounds.min_y) * max(0, height - 1) / y_denominator,
        )
        for x, y in points
    ]
    image = Image.new("L", (96, 96), 0)
    ImageDraw.Draw(image).polygon(local, fill=1)
    return np.asarray(image, dtype=np.uint8)


def rotation_retention(mask: np.ndarray, angle: float) -> float:
    original = int(mask.sum())
    require(original > 0, "A baseline building mask is empty")
    rotated = np.asarray(
        Image.fromarray(mask).rotate(angle, resample=PIL_NEAREST, expand=False, fillcolor=0),
        dtype=np.uint8,
    )
    return min(1.0, float(rotated.sum()) / original)


def geometry_gate_audit(
    rows: Sequence[Mapping[str, str]], master_rows: Mapping[str, Mapping[str, str]]
) -> dict[str, Any]:
    train = [row for row in rows if row["future_split"] == "TRAIN"]
    translation: dict[str, Any] = {}
    zoom: dict[str, Any] = {}
    rotation: dict[str, Any] = {}
    for fraction in (0.02, 0.05, 0.10):
        worst = []
        by_label: dict[str, list[float]] = defaultdict(list)
        for row in train:
            master = master_rows[row["sample_id"]]
            bounds = bounds_from_master(master)
            points = points_from_master(master)
            max_x = int(round(bounds.width * fraction))
            max_y = int(round(bounds.height * fraction))
            values = [
                polygon_containment_in_bounds(
                    points,
                    Bounds(
                        bounds.min_x + sx * max_x,
                        bounds.min_y + sy * max_y,
                        bounds.max_x + sx * max_x,
                        bounds.max_y + sy * max_y,
                    ),
                )
                for sx, sy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
            ]
            value = min(values)
            worst.append(value)
            by_label[row["label"]].append(value)
        translation[f"{fraction:.2f}"] = {
            "train_buildings": len(worst),
            "fraction_retaining_at_least_90pct": float(np.mean(np.asarray(worst) >= 0.90)),
            "minimum_retention": float(min(worst)),
            "major_fraction_retaining_at_least_90pct": float(np.mean(np.asarray(by_label["major damage"]) >= 0.90)),
            "destroyed_fraction_retaining_at_least_90pct": float(np.mean(np.asarray(by_label["destroyed"]) >= 0.90)),
        }
    for maximum_zoom in (1.05, 1.10, 1.20):
        values = []
        by_label: dict[str, list[float]] = defaultdict(list)
        for row in train:
            master = master_rows[row["sample_id"]]
            bounds = bounds_from_master(master)
            points = points_from_master(master)
            width = max(1, int(round(bounds.width / maximum_zoom)))
            height = max(1, int(round(bounds.height / maximum_zoom)))
            center_x = (bounds.min_x + bounds.max_x) / 2.0
            center_y = (bounds.min_y + bounds.max_y) / 2.0
            zoom_bounds = Bounds(
                int(round(center_x - (width - 1) / 2.0)),
                int(round(center_y - (height - 1) / 2.0)),
                int(round(center_x - (width - 1) / 2.0)) + width - 1,
                int(round(center_y - (height - 1) / 2.0)) + height - 1,
            )
            value = polygon_containment_in_bounds(points, zoom_bounds)
            values.append(value)
            by_label[row["label"]].append(value)
        zoom[f"{maximum_zoom:.2f}"] = {
            "train_buildings": len(values),
            "fraction_retaining_at_least_90pct": float(np.mean(np.asarray(values) >= 0.90)),
            "minimum_retention": float(min(values)),
            "major_fraction_retaining_at_least_90pct": float(np.mean(np.asarray(by_label["major damage"]) >= 0.90)),
            "destroyed_fraction_retaining_at_least_90pct": float(np.mean(np.asarray(by_label["destroyed"]) >= 0.90)),
        }
    for degrees in (15, 40):
        values = []
        by_label: dict[str, list[float]] = defaultdict(list)
        for row in train:
            mask = baseline_building_mask(master_rows[row["sample_id"]])
            value = min(
                rotation_retention(mask, angle)
                for angle in (-degrees, -degrees / 2.0, degrees / 2.0, degrees)
            )
            values.append(value)
            by_label[row["label"]].append(value)
        pass_rate = float(np.mean(np.asarray(values) >= 0.99))
        rotation[str(degrees)] = {
            "train_buildings": len(values),
            "required_retention": 0.99,
            "required_population_pass_rate": 0.95,
            "population_pass_rate": pass_rate,
            "major_pass_rate": float(np.mean(np.asarray(by_label["major damage"]) >= 0.99)),
            "destroyed_pass_rate": float(np.mean(np.asarray(by_label["destroyed"]) >= 0.99)),
            "minimum_retention": float(min(values)),
            "median_minimum_retention": float(np.median(values)),
            "decision": "PASS_TO_TRAINING_COST_GATE" if pass_rate >= 0.95 else "REJECT_GEOMETRY_GATE",
        }
    context_margin = {}
    for fraction in (0.0, 0.05, 0.10, 0.125, 0.15, 0.175, 0.20, 0.25, 0.35, 0.50):
        pixel_counts = []
        for row in rows:
            master = master_rows[row["sample_id"]]
            base_bounds = bounds_from_master(master)
            bounds = expanded_bounds(
                base_bounds,
                fraction,
                int(master["raster_width"]),
                int(master["raster_height"]),
            ) if fraction else base_bounds
            mask = polygon_mask(local_points(points_from_master(master), bounds, 96), 96)
            pixel_counts.append(int(mask.sum()))
        context_margin[f"{fraction:.3f}"] = {
            "samples": len(pixel_counts),
            "empty_targets": sum(value == 0 for value in pixel_counts),
            "minimum_target_pixels": min(pixel_counts),
            "median_target_pixels": float(np.median(pixel_counts)),
        }
    resolution_content = {}
    for size in (96, 160, 256, 384, 512, 768, 1024):
        by_role = {}
        for role in ("TRAIN", "VALIDATION"):
            long_sides = [
                max(int(row["source_crop_width"]), int(row["source_crop_height"]))
                for row in rows
                if row["future_split"] == role
            ]
            by_role[role] = {
                "samples": len(long_sides),
                "downsampled": sum(value > size for value in long_sides),
                "upsampled": sum(value < size for value in long_sides),
                "equal": sum(value == size for value in long_sides),
                "upsampled_fraction": float(np.mean(np.asarray(long_sides) < size)),
            }
        resolution_content[str(size)] = by_role
    return {
        "scope": "all 2,270 frozen TRAIN buildings",
        "translation_source_window": translation,
        "centered_zoom_in_extreme": zoom,
        "continuous_rotation": rotation,
        "context_margin_target_rasterization": context_margin,
        "resolution_native_content": resolution_content,
        "gate_thresholds": {
            "population_fraction_retaining_at_least_90pct": 0.95,
            "major_fraction_retaining_at_least_90pct": 0.90,
            "destroyed_fraction_retaining_at_least_90pct": 0.90,
            "minimum_any_building_retention": 0.80,
        },
        "model_training_performed": False,
    }


def run(config_path: Path, data_root: Path) -> dict[str, Any]:
    config = load_config(config_path)
    require(data_root.is_dir(), f"Data root does not exist: {data_root}")
    rows, master_rows, frozen = validate_frozen_dataset(config)
    variability = baseline_variability(config)
    source_rows, inventory = source_inventory(config, data_root, rows)
    stats = train_rgb_statistics(config, rows)
    dark = dark_rgb_audit(data_root, config, rows, master_rows)
    equivalence = equivalence_audit(config)
    matrix = flatten_matrix(config)
    costs = cost_estimates(matrix, variability)
    geometry = geometry_gate_audit(rows, master_rows)
    apply_dynamic_states(config, matrix, inventory, dark, geometry)

    local_root = project_path(config["artifacts"]["local_output_root"])
    report_root = project_path(config["artifacts"]["sanitized_report_root"])
    visuals = create_visual_evidence(config, data_root, rows, master_rows, source_rows, stats, local_root)

    source_csv = report_root / "source_inventory.csv"
    matrix_csv = report_root / "candidate_matrix.csv"
    variability_json = report_root / "baseline_variability.json"
    inventory_json = report_root / "pretraining_inventory.json"
    write_csv(source_csv, source_rows)
    write_csv(matrix_csv, matrix)
    write_json(variability_json, variability)
    summary = {
        "phase": 11,
        "status": "INDIVIDUAL_CANDIDATE_WORKFLOW_READY",
        "experiment_family_id": config["experiment_family_id"],
        "protocol_id": config["protocol_id"],
        "scientific_training_authorized": False,
        "population": EXPECTED_COUNTS,
        "matrix": {
            "logical_rows": len(matrix),
            "families": len(config["families"]),
            "configured_state_counts": dict(
                sorted(Counter(row["configured_preparation_state"] for row in matrix).items())
            ),
            "audited_state_counts": dict(
                sorted(Counter(row["audited_preparation_state"] for row in matrix).items())
            ),
        },
        "baseline_variability": variability,
        "source_inventory": inventory,
        "train_rgb_statistics": stats,
        "dark_rgb_audit": dark,
        "equivalence_audit": equivalence,
        "cost_estimates": costs,
        "geometry_gates": geometry,
        "visual_evidence": visuals,
        "approved_pretraining_decisions": config.get("approved_pretraining_decisions", {}),
        "individual_candidate_workflow": config["approved_pretraining_decisions"][
            "individual_candidate_workflow"
        ],
        "frozen_implementation": {
            "status": config["approved_pretraining_decisions"]["parameter_proposals"][
                "implementation_audit_status"
            ],
            "protocol": config["approved_pretraining_decisions"]["parameter_proposals"][
                "implementation_protocol"
            ],
            "a03_single_polygon_safety_amendment": config["approved_pretraining_decisions"][
                "parameter_proposals"
            ]["a03_single_polygon_safety_amendment"],
            "timing_epoch_authorized": False,
            "scientific_training_authorized": False,
        },
        "leakage_and_final_event": {
            "same_frozen_population": True,
            "same_train_validation_roles": True,
            "cross_role_group_overlap": 0,
            "materialized_augmentation_rows": 0,
            "final_event_seal_id": frozen["seal"]["seal_id"],
            "sealed_references": frozen["final_event_audit"]["sealed_references"],
            "final_event_source_reads": 0,
        },
        "external_actions": {
            "downloads": 0,
            "dependency_installs": 0,
            "external_services_accessed": 0,
        },
        "training": {
            "timing_epochs_run": 0,
            "scientific_runs_started": 0,
            "candidate_metrics_viewed": False,
        },
        "decision_required_from_miguel": [
            "Open a new chat for Y8-UAV-P02-AUTOCONTRAST and complete only that logical candidate "
            "through its no-training review gate.",
            "Do not start a timing epoch, scientific run, or the next logical candidate without the "
            "separate approval required by the individual-candidate workflow.",
        ],
    }
    write_json(inventory_json, summary)
    write_json(local_root / "preparation_details.json", summary)
    logger.info(
        json.dumps({"status": summary["status"], "logical_rows": len(matrix), "report": str(inventory_json)}),
        extra={"flush": True},
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run(args.config, args.data_root.resolve())


if __name__ == "__main__":
    main()
