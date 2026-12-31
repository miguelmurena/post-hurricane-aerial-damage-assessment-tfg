#!/usr/bin/env python3
"""Audit TRAIN-only numerical proposals for unresolved phase-11 treatments."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from uavdamage._logging import get_logger
from uavdamage._paths import ROOT
from uavdamage.experiments.yolo.phase11.prepare_yolov8_uav_phase11_registry import (
    Bounds,
    baseline_building_mask,
    bounds_from_master,
    contact_sheet,
    local_points,
    overlay_tile,
    points_from_master,
    polygon_containment_in_bounds,
    project_path,
    read_csv,
    require,
    sha256_file,
    write_csv,
    write_json,
)

logger = get_logger(__name__)


DEFAULT_CONFIG = ROOT / "configs/yolov8_uav_phase11_parameter_proposals.json"
DIRECTIONS = (
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1),
    (1, 1),
    (1, -1),
    (-1, 1),
    (-1, -1),
)
PIL_BILINEAR = getattr(Image, "Resampling", Image).BILINEAR


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    require(config["status"] == "APPROVED_FROZEN", "Proposal approval status changed")
    require(config["scientific_training_authorized"] is False, "Training was authorized silently")
    require(config["timing_epoch_authorized"] is False, "Timing was authorized silently")
    require(config["candidate_results_may_be_viewed"] is False, "Candidate results may not be viewed")
    require(config["dataset"]["allowed_role"] == "TRAIN", "Audit role changed")
    require(config["dataset"]["final_event"] == "Hurricane Laura", "Final event changed")
    require(config["approval"]["approved_by"] == "Miguel", "Parameter approval owner changed")
    require(len(config["approval"]["approved_variants"]) == 6, "Expected six approved variants")
    require(
        tuple(tuple(value) for value in config["UAV-A03"]["proposal"]["directions"]) == DIRECTIONS,
        "A03 directions changed",
    )
    return config


def load_frozen_train(config: Mapping[str, Any]) -> tuple[list[dict[str, str]], dict[str, dict[str, str]], Path]:
    manifest_path = project_path(config["dataset"]["materialized_manifest"])
    require(
        sha256_file(manifest_path) == config["dataset"]["expected_materialized_manifest_sha256"],
        "Materialized manifest changed",
    )
    all_rows = read_csv(manifest_path)
    train = [row for row in all_rows if row["future_split"] == "TRAIN"]
    require(len(train) == config["dataset"]["expected_train_rows"], "TRAIN population changed")
    require(all(row["event"] != config["dataset"]["final_event"] for row in train), "Final event entered TRAIN")
    require(all(row["augmentation_applied"] == "False" for row in train), "Augmentation entered frozen TRAIN")
    master = {row["sample_id"]: row for row in read_csv(project_path(config["dataset"]["master_manifest"]))}
    require(set(row["sample_id"] for row in train) <= master.keys(), "TRAIN sample missing from master manifest")
    return train, master, manifest_path.parent


def load_materialized(row: Mapping[str, str], dataset_root: Path) -> tuple[np.ndarray, np.ndarray]:
    image = np.asarray(Image.open(dataset_root / row["image_path"]).convert("RGB"), dtype=np.uint8)
    valid = np.asarray(Image.open(dataset_root / row["validity_path"]).convert("L"), dtype=np.uint8) > 0
    require(image.shape == (96, 96, 3), f"Unexpected image shape for {row['sample_id']}")
    require(valid.shape == (96, 96), f"Unexpected validity shape for {row['sample_id']}")
    require(np.all(image[~valid] == 0), f"Alpha-invalid RGB is not black for {row['sample_id']}")
    return image, valid


def luminance(image: np.ndarray) -> np.ndarray:
    value = image.astype(np.float64) / 255.0
    return 0.299 * value[..., 0] + 0.587 * value[..., 1] + 0.114 * value[..., 2]


def exterior_gradient_energy(gray: np.ndarray, exterior: np.ndarray) -> float:
    horizontal = exterior[:, :-1] & exterior[:, 1:]
    vertical = exterior[:-1, :] & exterior[1:, :]
    values: list[np.ndarray] = []
    if horizontal.any():
        values.append(np.abs(gray[:, 1:] - gray[:, :-1])[horizontal])
    if vertical.any():
        values.append(np.abs(gray[1:, :] - gray[:-1, :])[vertical])
    require(bool(values), "No adjacent exterior-pixel pair exists")
    return float(np.concatenate(values).mean())


def blurred_exterior(image: np.ndarray, valid: np.ndarray, building: np.ndarray, radius: float) -> np.ndarray:
    blurred = np.asarray(Image.fromarray(image).filter(ImageFilter.GaussianBlur(radius=radius)), dtype=np.uint8)
    result = image.copy()
    result[valid & ~building] = blurred[valid & ~building]
    result[~valid] = 0
    require(np.array_equal(result[valid & building], image[valid & building]), "P09 blur changed building pixels")
    return result


def attenuated_exterior(
    image: np.ndarray, valid: np.ndarray, building: np.ndarray, multiplier: float
) -> np.ndarray:
    result = image.copy()
    exterior = valid & ~building
    result[exterior] = np.rint(result[exterior].astype(np.float64) * multiplier).clip(0, 255).astype(np.uint8)
    result[~valid] = 0
    require(
        np.array_equal(result[valid & building], image[valid & building]),
        "P09 attenuation changed building pixels",
    )
    return result


def raster_step_limit(bounds: Bounds, dx: int, dy: int, raster_width: int, raster_height: int) -> int:
    limits: list[int] = []
    if dx > 0:
        limits.append((raster_width - 1) - bounds.max_x)
    elif dx < 0:
        limits.append(bounds.min_x)
    if dy > 0:
        limits.append((raster_height - 1) - bounds.max_y)
    elif dy < 0:
        limits.append(bounds.min_y)
    require(bool(limits), "A03 direction is zero")
    return max(0, min(limits))


def shifted_bounds(bounds: Bounds, direction: tuple[int, int], step: int) -> Bounds:
    dx, dy = direction
    return Bounds(
        bounds.min_x + dx * step,
        bounds.min_y + dy * step,
        bounds.max_x + dx * step,
        bounds.max_y + dy * step,
    )


def safe_polygon_containment(points: Sequence[tuple[float, float]], bounds: Bounds) -> float:
    try:
        return polygon_containment_in_bounds(points, bounds)
    except ValueError as error:
        if "fewer than three distinct vertices" not in str(error):
            raise
        return 0.0


def maximum_safe_step(
    points: Sequence[tuple[float, float]],
    bounds: Bounds,
    direction: tuple[int, int],
    target: float,
    raster_width: int,
    raster_height: int,
) -> tuple[int, float]:
    baseline = safe_polygon_containment(points, bounds)
    require(baseline > 0.0, "B00 contains no released-polygon area")
    low = 0
    high = raster_step_limit(bounds, *direction, raster_width, raster_height)
    while low < high:
        middle = (low + high + 1) // 2
        retained = min(
            1.0,
            safe_polygon_containment(points, shifted_bounds(bounds, direction, middle)) / baseline,
        )
        if retained + 1e-12 >= target:
            low = middle
        else:
            high = middle - 1
    retained = min(
        1.0,
        safe_polygon_containment(points, shifted_bounds(bounds, direction, low)) / baseline,
    )
    require(retained + 1e-12 >= target, "A03 maximum step violates its target")
    return low, retained


def deterministic_angle(sample_id: str, salt: str) -> float:
    digest = hashlib.sha256(f"{sample_id}|{salt}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") / (2**32) * 180.0


def shadow_field(
    building: np.ndarray, coverage: float, angle_degrees: float, radius: float
) -> tuple[np.ndarray, float]:
    require(building.any(), "Shadow building mask is empty")
    yy, xx = np.indices(building.shape, dtype=np.float64)
    angle = math.radians(angle_degrees)
    projection = math.cos(angle) * xx + math.sin(angle) * yy
    # The tiny index term breaks projection ties deterministically without a
    # perceptible change to the linear boundary. This keeps requested building
    # coverage exact to one rasterized building pixel.
    tie_break = np.arange(building.size, dtype=np.float64).reshape(building.shape) * 1e-9
    ordered_projection = projection + tie_break
    building_values = np.sort(ordered_projection[building])
    target_pixels = min(len(building_values) - 1, max(1, int(round(coverage * len(building_values)))))
    threshold = float((building_values[target_pixels - 1] + building_values[target_pixels]) / 2.0)
    hard = ordered_projection <= threshold
    soft = (
        np.asarray(
            Image.fromarray((hard.astype(np.uint8) * 255), mode="L").filter(
                ImageFilter.GaussianBlur(radius=radius)
            ),
            dtype=np.float64,
        )
        / 255.0
    )
    achieved = float(np.mean(hard[building]))
    return soft, achieved


def apply_shadow(image: np.ndarray, valid: np.ndarray, field: np.ndarray, transmission: float) -> np.ndarray:
    multiplier = 1.0 - (1.0 - transmission) * field
    result = np.rint(image.astype(np.float64) * multiplier[..., None]).clip(0, 255).astype(np.uint8)
    result[~valid] = 0
    return result


def quantiles(values: Sequence[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    require(array.size > 0 and np.isfinite(array).all(), "Cannot summarize invalid values")
    return {
        "minimum": float(np.min(array)),
        "q25": float(np.quantile(array, 0.25)),
        "median": float(np.median(array)),
        "q75": float(np.quantile(array, 0.75)),
        "maximum": float(np.max(array)),
        "mean": float(np.mean(array)),
    }


def summarize_group(rows: Sequence[Mapping[str, Any]], source_file: str, label: str) -> dict[str, Any]:
    selected = [
        row
        for row in rows
        if (not source_file or row["source_file"] == source_file)
        and (not label or row["label"] == label)
    ]
    require(bool(selected), "Empty proposal audit group")
    fields = (
        "shadow_proxy_dark_fraction",
        "shadow_proxy_transmission_q25_q75",
        "blur_reduction_r1_5",
        "blur_reduction_r3_0",
        "blur_reduction_r5_0",
        "attenuation_ratio_m0_75",
        "attenuation_ratio_m0_50",
        "attenuation_ratio_m0_25",
        "crop90_median_direction_max_step_fraction",
        "crop80_median_direction_max_step_fraction",
        "crop90_zero_direction_fraction",
        "crop80_zero_direction_fraction",
    )
    result: dict[str, Any] = {
        "source_file": source_file or "ALL",
        "label": label or "ALL",
        "samples": len(selected),
    }
    for field in fields:
        eligible = selected
        if field.startswith("blur_"):
            eligible = [row for row in selected if row["p09_blur_metric_eligible"]]
        elif field.startswith("attenuation_"):
            eligible = [row for row in selected if row["p09_attenuation_metric_eligible"]]
        result[f"{field}_median"] = (
            float(np.median([float(row[field]) for row in eligible])) if eligible else ""
        )
    return result


def _audit_training_samples(rows, dataset_root, master_rows, blur_radii, attenuation, targets):
    """Measure candidate transform effects on training samples for parameter selection."""
    audited: list[dict[str, Any]] = []
    for index, row in enumerate(rows, start=1):
        image, valid = load_materialized(row, dataset_root)
        master = master_rows[row["sample_id"]]
        building = baseline_building_mask(master).astype(bool) & valid
        exterior = valid & ~building
        require(building.any(), f"Empty valid building mask for {row['sample_id']}")
        gray = luminance(image)
        p09: dict[str, Any] = {}
        has_adjacent_exterior = bool(
            np.any(exterior[:, :-1] & exterior[:, 1:])
            or np.any(exterior[:-1, :] & exterior[1:, :])
        )
        base_gradient = exterior_gradient_energy(gray, exterior) if has_adjacent_exterior else 0.0
        blur_eligible = base_gradient > 0.0
        for radius in blur_radii:
            field = f"blur_reduction_r{str(radius).replace('.', '_')}"
            if blur_eligible:
                transformed = blurred_exterior(image, valid, building, radius)
                after = exterior_gradient_energy(luminance(transformed), exterior)
                p09[field] = 1.0 - after / base_gradient
            else:
                p09[field] = 0.0
        base_exterior_luminance = float(gray[exterior].mean()) if exterior.any() else 0.0
        attenuation_eligible = base_exterior_luminance > 0.0
        for multiplier in attenuation:
            field = f"attenuation_ratio_m{multiplier:.2f}".replace(".", "_")
            if attenuation_eligible:
                transformed = attenuated_exterior(image, valid, building, multiplier)
                ratio = float(luminance(transformed)[exterior].mean() / base_exterior_luminance)
                p09[field] = ratio
            else:
                p09[field] = 0.0

        building_values = gray[building]
        median_luminance = float(np.median(building_values))
        dark_fraction = float(np.mean(building_values < 0.65 * median_luminance)) if median_luminance > 0 else 0.0
        q25, q75 = np.quantile(building_values, [0.25, 0.75])
        transmission_proxy = float(q25 / q75) if q75 > 0 else 1.0

        bounds = bounds_from_master(master)
        points = points_from_master(master)
        a03: dict[str, Any] = {}
        for target in targets:
            steps: list[int] = []
            retentions: list[float] = []
            fractions: list[float] = []
            for direction in DIRECTIONS:
                step, retained = maximum_safe_step(
                    points,
                    bounds,
                    direction,
                    target,
                    int(master["raster_width"]),
                    int(master["raster_height"]),
                )
                steps.append(step)
                retentions.append(retained)
                component_denominator = min(
                    bounds.width if direction[0] else math.inf,
                    bounds.height if direction[1] else math.inf,
                )
                fractions.append(float(step / component_denominator))
            prefix = f"crop{int(target * 100)}"
            a03[f"{prefix}_minimum_retention_at_max"] = min(retentions)
            a03[f"{prefix}_minimum_direction_max_step_px"] = min(steps)
            a03[f"{prefix}_median_direction_max_step_px"] = float(np.median(steps))
            a03[f"{prefix}_median_direction_max_step_fraction"] = float(np.median(fractions))
            a03[f"{prefix}_zero_direction_fraction"] = float(np.mean(np.asarray(steps) == 0))
            a03[f"{prefix}_all_directions_nonzero"] = bool(all(step > 0 for step in steps))

        audited.append(
            {
                "sample_id": row["sample_id"],
                "source_file": row["source_file"],
                "event": row["event"],
                "label": row["label"],
                "class_id": int(row["class_id"]),
                "future_split": row["future_split"],
                "valid_building_pixels": int(building.sum()),
                "valid_exterior_pixels": int(exterior.sum()),
                "p09_blur_metric_eligible": blur_eligible,
                "p09_attenuation_metric_eligible": attenuation_eligible,
                "shadow_proxy_dark_fraction": dark_fraction,
                "shadow_proxy_transmission_q25_q75": transmission_proxy,
                **p09,
                **a03,
            }
        )
        if index % 500 == 0:
            logger.info(f"audited {index}/{len(rows)} TRAIN samples", extra={"flush": True})
    return audited


def audit_train(
    config: Mapping[str, Any],
    rows: Sequence[Mapping[str, str]],
    master_rows: Mapping[str, Mapping[str, str]],
    dataset_root: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    blur_radii = [float(value) for value in config["UAV-P09"]["blur"]["candidate_gaussian_radius_px"]]
    attenuation = [float(value) for value in config["UAV-P09"]["attenuation"]["candidate_multipliers"]]
    targets = [float(value) for value in config["UAV-A03"]["targets"]]
    require(blur_radii == [1.5, 3.0, 5.0], "P09 blur grid changed")
    require(attenuation == [0.75, 0.5, 0.25], "P09 attenuation grid changed")
    require(targets == [0.9, 0.8], "A03 targets changed")
    audited = _audit_training_samples(rows, dataset_root, master_rows, blur_radii, attenuation, targets)

    by_source = sorted({row["source_file"] for row in audited})
    blur_candidates: dict[str, Any] = {}
    selected_radius: float | None = None
    for radius in blur_radii:
        field = f"blur_reduction_r{str(radius).replace('.', '_')}"
        eligible_rows = [row for row in audited if row["p09_blur_metric_eligible"]]
        require(bool(eligible_rows), "No sample is eligible for the P09 blur metric")
        overall = float(np.median([row[field] for row in eligible_rows]))
        source_medians = {
            source: float(np.median([row[field] for row in eligible_rows if row["source_file"] == source]))
            for source in by_source
        }
        passes = overall >= 0.50 and min(source_medians.values()) >= 0.45
        blur_candidates[str(radius)] = {
            "overall_median_gradient_reduction": overall,
            "source_median_gradient_reduction": source_medians,
            "passes_predeclared_rule": passes,
        }
        if passes and selected_radius is None:
            selected_radius = radius

    attenuation_candidates: dict[str, Any] = {}
    selected_multiplier = min(
        attenuation,
        key=lambda multiplier: abs(
            float(
                np.median(
                    [
                        row[f"attenuation_ratio_m{multiplier:.2f}".replace('.', '_')]
                        for row in audited
                        if row["p09_attenuation_metric_eligible"]
                    ]
                )
            )
            - 0.50
        ),
    )
    for multiplier in attenuation:
        field = f"attenuation_ratio_m{multiplier:.2f}".replace(".", "_")
        ratio = float(np.median([row[field] for row in audited if row["p09_attenuation_metric_eligible"]]))
        attenuation_candidates[str(multiplier)] = {
            "overall_median_exterior_luminance_ratio": ratio,
            "distance_from_target_0_50": abs(ratio - 0.50),
            "selected_by_rule": multiplier == selected_multiplier,
        }
    require(
        selected_radius == float(config["UAV-P09"]["blur"]["approved_gaussian_radius_px"]),
        "Frozen P09 blur radius no longer matches the TRAIN-only selection rule",
    )
    require(
        selected_multiplier == float(config["UAV-P09"]["attenuation"]["approved_exterior_multiplier"]),
        "Frozen P09 attenuation no longer matches the TRAIN-only selection rule",
    )

    a03_summary: dict[str, Any] = {}
    for target in targets:
        prefix = f"crop{int(target * 100)}"
        a03_summary[prefix] = {
            "target_minimum_polygon_retention": target,
            "minimum_observed_retention_at_direction_specific_maximum": float(
                min(row[f"{prefix}_minimum_retention_at_max"] for row in audited)
            ),
            "median_of_sample_median_direction_max_step_px": float(
                np.median([row[f"{prefix}_median_direction_max_step_px"] for row in audited])
            ),
            "median_of_sample_median_direction_max_step_fraction": float(
                np.median([row[f"{prefix}_median_direction_max_step_fraction"] for row in audited])
            ),
            "buildings_with_all_eight_directions_nonzero": int(
                sum(bool(row[f"{prefix}_all_directions_nonzero"]) for row in audited)
            ),
            "buildings_with_all_eight_directions_nonzero_fraction": float(
                np.mean([bool(row[f"{prefix}_all_directions_nonzero"]) for row in audited])
            ),
            "population_median_zero_direction_fraction": float(
                np.median([row[f"{prefix}_zero_direction_fraction"] for row in audited])
            ),
        }

    summary = {
        "UAV-P09": {
            "blur": {
                "candidates": blur_candidates,
                "recommended_gaussian_radius_px": selected_radius,
                "recommendation_status": config["UAV-P09"]["blur"]["review_status"]
                if selected_radius is not None
                else "BLOCKED_NO_RADIUS_PASSED",
                "building_pixel_maximum_absolute_difference": 0,
                "metric_eligible_samples": int(sum(row["p09_blur_metric_eligible"] for row in audited)),
                "no_measurable_exterior_samples": int(
                    sum(not row["p09_blur_metric_eligible"] for row in audited)
                ),
            },
            "attenuation": {
                "candidates": attenuation_candidates,
                "recommended_exterior_multiplier": selected_multiplier,
                "recommendation_status": config["UAV-P09"]["attenuation"]["review_status"],
                "building_pixel_maximum_absolute_difference": 0,
                "metric_eligible_samples": int(sum(row["p09_attenuation_metric_eligible"] for row in audited)),
                "zero_exterior_luminance_samples": int(
                    sum(not row["p09_attenuation_metric_eligible"] for row in audited)
                ),
            },
        },
        "UAV-A03": a03_summary,
        "UAV-A05": {
            "proxy_dark_fraction": quantiles([row["shadow_proxy_dark_fraction"] for row in audited]),
            "proxy_transmission_q25_q75": quantiles(
                [row["shadow_proxy_transmission_q25_q75"] for row in audited]
            ),
            "interpretation": "descriptive dark-region proxy only; not a shadow label",
            "observed_condition_status": "BLOCKED_PROXY_CANNOT_IDENTIFY_REAL_SHADOWS",
        },
    }
    return audited, summary


def geometry_tile(
    master: Mapping[str, str],
    direction: tuple[int, int],
    target: float,
    class_id: int,
    caption: str,
    size: int = 112,
) -> Image.Image:
    bounds = bounds_from_master(master)
    points = points_from_master(master)
    step, retained = maximum_safe_step(
        points,
        bounds,
        direction,
        target,
        int(master["raster_width"]),
        int(master["raster_height"]),
    )
    candidate = shifted_bounds(bounds, direction, step)
    xs = [bounds.min_x, bounds.max_x, candidate.min_x, candidate.max_x, *(point[0] for point in points)]
    ys = [bounds.min_y, bounds.max_y, candidate.min_y, candidate.max_y, *(point[1] for point in points)]
    margin = max(2.0, 0.05 * max(max(xs) - min(xs), max(ys) - min(ys)))
    min_x, max_x = min(xs) - margin, max(xs) + margin
    min_y, max_y = min(ys) - margin, max(ys) + margin
    scale = min((size - 12) / max(1.0, max_x - min_x), (size - 12) / max(1.0, max_y - min_y))

    def xy(point: tuple[float, float]) -> tuple[float, float]:
        return (6 + (point[0] - min_x) * scale, 6 + (point[1] - min_y) * scale)

    image = Image.new("RGB", (size, size + 24), "white")
    draw = ImageDraw.Draw(image)
    original_rect = [xy((bounds.min_x, bounds.min_y)), xy((bounds.max_x, bounds.max_y))]
    candidate_rect = [xy((candidate.min_x, candidate.min_y)), xy((candidate.max_x, candidate.max_y))]
    draw.rectangle(original_rect, outline=(110, 110, 110), width=2)
    draw.rectangle(candidate_rect, outline=(28, 120, 180), width=3)
    color = ((52, 152, 219), (245, 190, 48), (239, 118, 33), (209, 54, 54))[class_id]
    draw.polygon([xy(point) for point in points], fill=(*color,), outline=(30, 30, 30))
    draw.text((3, size + 4), f"{caption} s={step} r={retained:.1%}"[:31], fill="black", font=ImageFont.load_default())
    return image


def proxy_overlay(image: np.ndarray, valid: np.ndarray, building: np.ndarray) -> np.ndarray:
    result = image.copy()
    gray = luminance(image)
    values = gray[building]
    median = float(np.median(values))
    proxy = building & valid & (gray < 0.65 * median)
    result[proxy] = np.rint(0.35 * result[proxy] + 0.65 * np.asarray([220, 30, 30])).astype(np.uint8)
    return result


def create_visuals(
    config: Mapping[str, Any],
    rows: Sequence[Mapping[str, str]],
    master_rows: Mapping[str, Mapping[str, str]],
    dataset_root: Path,
    summary: Mapping[str, Any],
) -> list[str]:
    visual_manifest = read_csv(project_path(config["common_visual_sample_manifest"]))
    selected_ids = [row["sample_id"] for row in visual_manifest]
    by_id = {row["sample_id"]: row for row in rows}
    require(len(selected_ids) == 20 and set(selected_ids) <= by_id.keys(), "Common visual sample set changed")
    output_root = project_path(config["artifacts"]["local_visual_root"])
    p09_tiles: list[list[Image.Image]] = []
    a03_tiles: list[list[Image.Image]] = []
    a05_tiles: list[list[Image.Image]] = []
    row_labels: list[str] = []
    recommended_radius = summary["UAV-P09"]["blur"]["recommended_gaussian_radius_px"]
    require(recommended_radius is not None, "No P09 blur recommendation exists")
    for row_index, sample_id in enumerate(selected_ids):
        row = by_id[sample_id]
        master = master_rows[sample_id]
        image, valid = load_materialized(row, dataset_root)
        building = baseline_building_mask(master).astype(bool) & valid
        local = local_points(points_from_master(master), bounds_from_master(master), 96)
        class_id = int(row["class_id"])
        p09_tiles.append(
            [
                overlay_tile(image, local, class_id, "B00"),
                overlay_tile(blurred_exterior(image, valid, building, 1.5), local, class_id, "blur 1.5"),
                overlay_tile(blurred_exterior(image, valid, building, 3.0), local, class_id, "blur 3.0"),
                overlay_tile(blurred_exterior(image, valid, building, 5.0), local, class_id, "blur 5.0"),
                overlay_tile(attenuated_exterior(image, valid, building, 0.75), local, class_id, "atten. 0.75"),
                overlay_tile(attenuated_exterior(image, valid, building, 0.50), local, class_id, "atten. 0.50"),
                overlay_tile(attenuated_exterior(image, valid, building, 0.25), local, class_id, "atten. 0.25"),
            ]
        )
        direction = DIRECTIONS[row_index % len(DIRECTIONS)]
        a03_tiles.append(
            [
                overlay_tile(image, local, class_id, "B00 image"),
                geometry_tile(master, direction, 0.90, class_id, "90%"),
                geometry_tile(master, direction, 0.80, class_id, "80%"),
            ]
        )
        soft_field, soft_coverage = shadow_field(building, 0.175, deterministic_angle(sample_id, "soft"), 3.0)
        moderate_field, moderate_coverage = shadow_field(
            building, 0.375, deterministic_angle(sample_id, "moderate"), 4.5
        )
        a05_tiles.append(
            [
                overlay_tile(image, local, class_id, "B00"),
                overlay_tile(proxy_overlay(image, valid, building), local, class_id, "dark proxy"),
                overlay_tile(
                    apply_shadow(image, valid, soft_field, 0.775), local, class_id, f"soft {soft_coverage:.0%}"
                ),
                overlay_tile(
                    apply_shadow(image, valid, moderate_field, 0.65),
                    local,
                    class_id,
                    f"moderate {moderate_coverage:.0%}",
                ),
            ]
        )
        row_labels.append(f"{row['source_file'][:21]}\n{row['label']}\n{sample_id[:8]}")

    paths = [
        output_root / "P09_parameter_grid.png",
        output_root / "A03_crop_geometry_proposals.png",
        output_root / "A05_shadow_proposals.png",
    ]
    contact_sheet(
        "UAV-P09 parameter proposals - same 20 TRAIN buildings",
        ["B00", "blur 1.5", "blur 3", "blur 5", "atten .75", "atten .50", "atten .25"],
        row_labels,
        p09_tiles,
        paths[0],
    )
    contact_sheet(
        "UAV-A03 geometry-only proposals - gray original, blue candidate window",
        ["B00 image", "crop90 geometry", "crop80 geometry"],
        row_labels,
        a03_tiles,
        paths[1],
    )
    contact_sheet(
        "UAV-A05 proposals - red is a dark-pixel proxy, not a shadow label",
        ["B00", "dark proxy", "soft 10-25", "moderate 25-50"],
        row_labels,
        a05_tiles,
        paths[2],
    )
    return [path.relative_to(ROOT).as_posix() for path in paths]


def run(config_path: Path) -> dict[str, Any]:
    config = load_config(config_path)
    rows, master_rows, dataset_root = load_frozen_train(config)
    audited, audit_summary = audit_train(config, rows, master_rows, dataset_root)
    sources = sorted({row["source_file"] for row in audited})
    labels = ["no damage", "minor damage", "major damage", "destroyed"]
    groups = [summarize_group(audited, "", "")]
    groups.extend(summarize_group(audited, source, "") for source in sources)
    groups.extend(summarize_group(audited, "", label) for label in labels)
    groups.extend(
        summarize_group(audited, source, label)
        for source in sources
        for label in labels
        if any(row["source_file"] == source and row["label"] == label for row in audited)
    )
    visual_paths = create_visuals(config, rows, master_rows, dataset_root, audit_summary)
    output = {
        "proposal_id": config["proposal_id"],
        "status": "APPROVED_FROZEN_IMPLEMENTATION_AUDIT_PASS_REQUIRES_TIMING_APPROVAL",
        "scientific_training_authorized": False,
        "timing_epoch_authorized": False,
        "candidate_results_viewed": False,
        "approval": config["approval"],
        "implementation_audit": {
            "status": "PASS_READY_FOR_VISUAL_REVIEW_AND_TIMING_APPROVAL",
            "transform_protocol": "Y8-UAV-P11-FROZEN-TRANSFORMS-v2",
            "sanitized_report": "reports/yolov8_uav/Y8-UAV-REGISTRY-REPEAT-v1/frozen_implementation_audit.json",
            "loader_integration_report": (
                "reports/yolov8_uav/Y8-UAV-REGISTRY-REPEAT-v1/frozen_loader_integration_audit.json"
            ),
            "timing_epoch_authorized": False,
            "scientific_training_authorized": False,
        },
        "scope": {
            "role": "TRAIN only",
            "samples": len(rows),
            "sources": len(sources),
            "labels": labels,
            "validation_samples_read": 0,
            "final_event_references": 0,
            "final_event_source_reads": 0,
        },
        "proposals": {
            "UAV-P09": {**config["UAV-P09"], **audit_summary["UAV-P09"]},
            "UAV-A03": {**config["UAV-A03"], "audit": audit_summary["UAV-A03"]},
            "UAV-A05": {**config["UAV-A05"], "audit": audit_summary["UAV-A05"]},
        },
        "visual_evidence": {
            "selection": "same 20 deterministic TRAIN buildings used by the registry preparation",
            "artifacts": visual_paths,
            "A03_limitation": (
                "geometry-only because the proposal audit uses the frozen materialized dataset and "
                "master geometry, not source GeoTIFF pixels"
            ),
            "A05_limitation": (
                "the red overlay is a dark-region proxy and must not be interpreted as ground-truth shadow"
            ),
        },
        "external_actions": {"downloads": 0, "dependency_installs": 0, "external_services_accessed": 0},
        "training": {"scientific_runs_started": 0, "timing_epochs_run": 0},
        "next_gate": (
            "Review the passing implementation evidence and request separate approval before any timing "
            "epoch or scientific run"
        ),
    }
    write_json(project_path(config["artifacts"]["sanitized_json"]), output)
    write_csv(project_path(config["artifacts"]["sanitized_group_csv"]), groups)
    write_csv(project_path(config["artifacts"]["local_sample_csv"]), audited)
    logger.info(
        json.dumps(
            {
                "status": output["status"],
                "train_samples": len(rows),
                "recommended_blur_radius_px": audit_summary["UAV-P09"]["blur"]["recommended_gaussian_radius_px"],
                "recommended_attenuation": audit_summary["UAV-P09"]["attenuation"]["recommended_exterior_multiplier"],
            }
        ),
        extra={"flush": True},
    )
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run(args.config.resolve())


if __name__ == "__main__":
    main()
