#!/usr/bin/env python3
"""Materialize and validate the frozen phase-7 YOLOv8 UAV dataset.

The builder fails closed unless the phase-6 manifest fingerprints still match.
It writes one 96x96 RGB PNG, one normalized YOLO segmentation label, and one
binary alpha-validity sidecar for every eligible frozen row. Generated imagery
and dataset artifacts remain under the Git-ignored outputs directory.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import rasterio
from PIL import Image, ImageDraw, ImageFont
from rasterio.enums import Resampling

from uavdamage._logging import get_logger
from uavdamage.validity.audit_and_freeze_yolov8_uav_split import (
    audit_split,
    load_config as load_freeze_config,
)
from uavdamage.data.build_yolov8_uav_master_manifest import (
    Bounds,
    alpha_band_index,
    render_crop,
    sha256_file,
)
from uavdamage.validity.validate_yolov8_uav_final_event_seal import (
    audit_manifest,
    load_seal,
)

logger = get_logger(__name__)


DEFAULT_CONFIG = Path("configs/yolov8_uav_dataset.json")
DEFAULT_OUTPUT_DIR = Path("outputs/local_context/yolov8_uav_phase7_dataset")
PIL_NEAREST = (
    Image.Resampling.NEAREST
    if hasattr(Image, "Resampling")
    else Image.NEAREST
)
MATERIALIZED_FIELDS = (
    "sample_id",
    "future_split",
    "dataset_role",
    "source_file",
    "event",
    "label",
    "class_id",
    "building_id",
    "building_group_id",
    "split_group_id",
    "image_path",
    "label_path",
    "validity_path",
    "image_file_sha256",
    "image_raw_sha256",
    "expected_image_raw_sha256",
    "label_sha256",
    "validity_sha256",
    "width",
    "height",
    "polygon_point_count",
    "polygon_area_fraction",
    "box_min_x",
    "box_min_y",
    "box_max_x",
    "box_max_y",
    "polygon_mask_pixel_count",
    "supervised_polygon_pixel_count",
    "ignored_polygon_pixel_count",
    "rendered_polygon_invalid_fraction",
    "valid_pixel_count",
    "valid_pixel_fraction",
    "source_crop_width",
    "source_crop_height",
    "source_crop_clipped_to_raster",
    "native_polygon_alpha_invalid_fraction",
    "augmentation_applied",
    "dark_rgb_validity_used",
    "global_auto_contrast_applied",
    "median_3x3_applied",
)
EXCLUSION_FIELDS = (
    "sample_id",
    "future_split",
    "source_file",
    "event",
    "label",
    "class_id",
    "building_id",
    "building_group_id",
    "split_group_id",
    "exclusion_reason",
    "crop_clipped_to_raster",
    "visible_component_count",
    "visible_component_pixel_counts_json",
    "visible_component_supervised_pixel_counts_json",
    "native_polygon_alpha_invalid_fraction",
    "decision_date",
    "approved_by",
)


class DatasetBuildError(ValueError):
    """Raised when phase-7 materialization cannot proceed safely."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise DatasetBuildError(message)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as source:
        value = json.load(source)
    _require(isinstance(value, dict), f"Expected a JSON object: {path}")
    return value


def load_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = load_json(path)
    validate_config(config)
    return config


def validate_config(config: Mapping[str, Any]) -> None:
    _require(config.get("dataset_id") == "Y8-UAV-DATASET-v1", "Wrong dataset ID")
    _require(config.get("protocol_id") == "Y8-UAV-PROTOCOL-v1", "Wrong protocol ID")
    _require(
        config.get("master_manifest_id") == "Y8-UAV-MASTER-MANIFEST-v1",
        "Wrong master-manifest ID",
    )
    _require(config.get("split_id") == "Y8-UAV-SPLIT-v1", "Wrong split ID")
    _require(
        config.get("split_freeze_id") == "Y8-UAV-SPLIT-FREEZE-v1",
        "Wrong split-freeze ID",
    )
    _require(config.get("phase") == 7, "Dataset configuration must belong to phase 7")
    _require(config.get("roles") == {"TRAIN": "train", "VALIDATION": "val"}, "Wrong roles")
    _require(
        config.get("classes")
        == [
            {"id": 0, "name": "no damage", "slug": "no_damage"},
            {"id": 1, "name": "minor damage", "slug": "minor_damage"},
            {"id": 2, "name": "major damage", "slug": "major_damage"},
            {"id": 3, "name": "destroyed", "slug": "destroyed"},
        ],
        "Four-class mapping changed",
    )
    expected = config.get("expected_counts", {})
    _require(
        expected
        == {
            "frozen_train": 2270,
            "frozen_validation": 973,
            "frozen_total": 3243,
            "materialized_train": 2270,
            "materialized_validation": 972,
            "materialized_total": 3242,
            "materialization_exclusions": 1,
            "nonempty_role_source_class_cells": 39,
        },
        "Wrong counts",
    )
    materialization = config.get("materialization", {})
    _require(materialization.get("input_size") == 96, "Input size must remain 96")
    _require(materialization.get("context_margin_fraction") == 0.0, "Margin must remain 0%")
    _require(materialization.get("preserve_aspect_ratio") is True, "Aspect ratio changed")
    _require(materialization.get("square_padding") == "symmetric_black", "Padding changed")
    _require(materialization.get("rgb_interpolation") == "bilinear", "RGB interpolation changed")
    _require(materialization.get("alpha_interpolation") == "nearest", "Alpha interpolation changed")
    _require(materialization.get("instances_per_image") == 1, "Each image must contain one target")
    _require(materialization.get("validity_sidecar_suffix") == ".valid.png", "Wrong sidecar suffix")
    multipart = config.get("multipart_visible_target_policy", {})
    _require(multipart.get("status") == "APPROVED", "Multipart policy is not approved")
    _require(
        multipart.get("current_action") == "exclude deterministically",
        "Multipart edge cases must use the approved exclusion rule",
    )
    _require(multipart.get("decision_date") == "2026-08-08", "Decision date changed")
    _require(multipart.get("approved_by") == "Miguel", "Approver changed")
    excluded_ids = multipart.get("expected_excluded_sample_ids", [])
    _require(len(excluded_ids) == 1 and len(excluded_ids[0]) == 64, "Expected exclusion changed")
    alpha = config.get("alpha_policy", {})
    _require(alpha.get("valid_when") == "alpha > 0", "Alpha validity changed")
    _require(alpha.get("invalid_rgb_fill") == [0, 0, 0], "Invalid RGB fill changed")
    _require(alpha.get("target_ignore_value") == 255, "IGNORE value changed")
    _require(
        alpha.get("rejection_operator") == ">" and alpha.get("rejection_threshold") == 0.5,
        "Alpha rejection must remain strictly greater than 0.50",
    )
    prohibited = set(config.get("prohibited_processing", []))
    _require(
        {
            "dark_rgb_missing_data_heuristic",
            "global_auto_contrast",
            "median_3x3_denoising",
            "augmentation",
        }.issubset(prohibited),
        "A prohibited transform is not blocked",
    )
    digest = str(config.get("expected_combined_manifest_fingerprint_sha256", ""))
    _require(len(digest) == 64, "Frozen combined manifest digest is missing")
    visual = config.get("visual_review", {})
    _require(visual.get("role") == "VALIDATION", "Visual review must use validation")
    _require(visual.get("samples_per_source_class") == 1, "One example per cell is required")
    _require(visual.get("expected_examples") == 20, "Twenty review examples are required")
    _require(config.get("source_hash_verification_required") is True, "Source hashes must be verified")
    _require(config.get("claim_boundary") == "within-source validation only", "Claim boundary changed")


def read_csv(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        fields = list(reader.fieldnames or [])
        _require(bool(fields), f"CSV has no header: {path}")
        return list(reader), fields


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def parse_bool(value: str, field: str) -> bool:
    normalized = value.strip().casefold()
    _require(normalized in {"true", "false"}, f"Ambiguous {field}: {value!r}")
    return normalized == "true"


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def compact_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def polygon_area(points: Sequence[tuple[float, float]]) -> float:
    return abs(
        sum(
            points[index][0] * points[(index + 1) % len(points)][1]
            - points[(index + 1) % len(points)][0] * points[index][1]
            for index in range(len(points))
        )
    ) / 2.0


def _clean_polygon(points: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    cleaned: list[tuple[float, float]] = []
    for point in points:
        candidate = (float(point[0]), float(point[1]))
        if not cleaned or candidate != cleaned[-1]:
            cleaned.append(candidate)
    if len(cleaned) > 1 and cleaned[0] == cleaned[-1]:
        cleaned.pop()
    return cleaned


def _orientation(
    left: tuple[float, float],
    middle: tuple[float, float],
    right: tuple[float, float],
) -> float:
    return (middle[0] - left[0]) * (right[1] - left[1]) - (
        middle[1] - left[1]
    ) * (right[0] - left[0])


def _on_segment(
    left: tuple[float, float],
    right: tuple[float, float],
    point: tuple[float, float],
    epsilon: float = 1e-10,
) -> bool:
    return (
        min(left[0], right[0]) - epsilon <= point[0] <= max(left[0], right[0]) + epsilon
        and min(left[1], right[1]) - epsilon <= point[1] <= max(left[1], right[1]) + epsilon
    )


def _segments_intersect(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
    d: tuple[float, float],
    epsilon: float = 1e-10,
) -> bool:
    values = (
        _orientation(a, b, c),
        _orientation(a, b, d),
        _orientation(c, d, a),
        _orientation(c, d, b),
    )
    if (
        ((values[0] > epsilon and values[1] < -epsilon) or (values[0] < -epsilon and values[1] > epsilon))
        and ((values[2] > epsilon and values[3] < -epsilon) or (values[2] < -epsilon and values[3] > epsilon))
    ):
        return True
    return (
        (abs(values[0]) <= epsilon and _on_segment(a, b, c, epsilon))
        or (abs(values[1]) <= epsilon and _on_segment(a, b, d, epsilon))
        or (abs(values[2]) <= epsilon and _on_segment(c, d, a, epsilon))
        or (abs(values[3]) <= epsilon and _on_segment(c, d, b, epsilon))
    )


def validate_polygon(points: Sequence[tuple[float, float]], name: str) -> None:
    _require(len(points) >= 3, f"{name} has fewer than three points")
    _require(len(set(points)) >= 3, f"{name} has fewer than three unique points")
    _require(all(math.isfinite(value) for point in points for value in point), f"{name} is non-finite")
    _require(polygon_area(points) > 1e-12, f"{name} has zero area")
    count = len(points)
    for left in range(count):
        for right in range(left + 1, count):
            if right == left or right == (left + 1) % count or left == (right + 1) % count:
                continue
            _require(
                not _segments_intersect(
                    points[left],
                    points[(left + 1) % count],
                    points[right],
                    points[(right + 1) % count],
                ),
                f"{name} self-intersects",
            )


def _clip_edge(
    points: Sequence[tuple[float, float]],
    inside: Any,
    intersection: Any,
) -> list[tuple[float, float]]:
    if not points:
        return []
    output: list[tuple[float, float]] = []
    previous = points[-1]
    previous_inside = inside(previous)
    for current in points:
        current_inside = inside(current)
        if current_inside:
            if not previous_inside:
                output.append(intersection(previous, current))
            output.append(current)
        elif previous_inside:
            output.append(intersection(previous, current))
        previous = current
        previous_inside = current_inside
    return output


def clip_polygon_to_bounds(
    points: Sequence[tuple[float, float]], bounds: Bounds
) -> list[tuple[float, float]]:
    """Intersect a simple polygon with the visible raster crop rectangle."""
    clipped = _clean_polygon(points)

    def vertical_intersection(
        left: tuple[float, float], right: tuple[float, float], x_value: float
    ) -> tuple[float, float]:
        if math.isclose(left[0], right[0]):
            return (x_value, left[1])
        ratio = (x_value - left[0]) / (right[0] - left[0])
        return (x_value, left[1] + ratio * (right[1] - left[1]))

    def horizontal_intersection(
        left: tuple[float, float], right: tuple[float, float], y_value: float
    ) -> tuple[float, float]:
        if math.isclose(left[1], right[1]):
            return (left[0], y_value)
        ratio = (y_value - left[1]) / (right[1] - left[1])
        return (left[0] + ratio * (right[0] - left[0]), y_value)

    clipped = _clip_edge(
        clipped,
        lambda point: point[0] >= bounds.min_x,
        lambda left, right: vertical_intersection(left, right, bounds.min_x),
    )
    clipped = _clip_edge(
        clipped,
        lambda point: point[0] <= bounds.max_x,
        lambda left, right: vertical_intersection(left, right, bounds.max_x),
    )
    clipped = _clip_edge(
        clipped,
        lambda point: point[1] >= bounds.min_y,
        lambda left, right: horizontal_intersection(left, right, bounds.min_y),
    )
    clipped = _clip_edge(
        clipped,
        lambda point: point[1] <= bounds.max_y,
        lambda left, right: horizontal_intersection(left, right, bounds.max_y),
    )
    clipped = _clean_polygon(clipped)
    validate_polygon(clipped, "clipped polygon")
    return clipped


def output_geometry(bounds: Bounds, input_size: int) -> tuple[int, int, int, int]:
    side = max(bounds.width, bounds.height)
    output_width = max(1, int(round(input_size * bounds.width / side)))
    output_height = max(1, int(round(input_size * bounds.height / side)))
    return (
        output_width,
        output_height,
        (input_size - output_width) // 2,
        (input_size - output_height) // 2,
    )


def normalized_polygon(
    points: Sequence[tuple[float, float]], bounds: Bounds, input_size: int
) -> list[tuple[float, float]]:
    clipped = clip_polygon_to_bounds(points, bounds)
    output_width, output_height, offset_x, offset_y = output_geometry(bounds, input_size)
    normalized = [
        (
            (offset_x + (x_value - bounds.min_x) * output_width / bounds.width) / input_size,
            (offset_y + (y_value - bounds.min_y) * output_height / bounds.height) / input_size,
        )
        for x_value, y_value in clipped
    ]
    normalized = [
        (min(1.0, max(0.0, x_value)), min(1.0, max(0.0, y_value)))
        for x_value, y_value in normalized
    ]
    validate_polygon(normalized, "normalized polygon")
    _require(
        all(0.0 <= value <= 1.0 for point in normalized for value in point),
        "Normalized polygon is outside [0, 1]",
    )
    return normalized


def parse_yolo_label(text: str) -> tuple[int, list[tuple[float, float]]]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    _require(len(lines) == 1, "Each label file must contain exactly one instance")
    tokens = lines[0].split()
    _require(len(tokens) >= 7 and len(tokens) % 2 == 1, "Malformed YOLO polygon label")
    try:
        class_id = int(tokens[0])
        values = [float(value) for value in tokens[1:]]
    except ValueError as exc:
        raise DatasetBuildError("YOLO label contains a non-numeric value") from exc
    points = list(zip(values[0::2], values[1::2]))
    validate_polygon(points, "YOLO polygon")
    _require(all(0.0 <= value <= 1.0 for point in points for value in point), "YOLO coordinate outside [0, 1]")
    return class_id, points


def rasterize_polygon(
    points: Sequence[tuple[float, float]], input_size: int
) -> np.ndarray:
    image = Image.new("L", (input_size, input_size), 0)
    pixel_points = [
        (x_value * input_size, y_value * input_size) for x_value, y_value in points
    ]
    ImageDraw.Draw(image).polygon(pixel_points, fill=1)
    return np.asarray(image, dtype=bool)


def visible_polygon_mask(
    points: Sequence[tuple[float, float]], bounds: Bounds, input_size: int
) -> np.ndarray:
    """Rasterize the source polygon as it is visible inside the clipped crop."""
    output_width, output_height, offset_x, offset_y = output_geometry(bounds, input_size)
    pixel_points = [
        (
            offset_x + (x_value - bounds.min_x) * output_width / bounds.width,
            offset_y + (y_value - bounds.min_y) * output_height / bounds.height,
        )
        for x_value, y_value in _clean_polygon(points)
    ]
    image = Image.new("L", (input_size, input_size), 0)
    ImageDraw.Draw(image).polygon(pixel_points, fill=1)
    mask = np.asarray(image, dtype=bool)
    _require(bool(mask.any()), "Visible polygon mask is empty")
    return mask


def connected_component_masks(mask: np.ndarray) -> list[np.ndarray]:
    """Return deterministic 8-connected components for a binary mask."""
    binary = np.asarray(mask, dtype=bool)
    _require(binary.ndim == 2, "Connected-component input must be two-dimensional")
    height, width = binary.shape
    seen = np.zeros_like(binary, dtype=bool)
    components: list[np.ndarray] = []
    for start_y in range(height):
        for start_x in range(width):
            if not binary[start_y, start_x] or seen[start_y, start_x]:
                continue
            component = np.zeros_like(binary, dtype=bool)
            stack = [(start_y, start_x)]
            seen[start_y, start_x] = True
            while stack:
                y_value, x_value = stack.pop()
                component[y_value, x_value] = True
                for delta_y in (-1, 0, 1):
                    for delta_x in (-1, 0, 1):
                        if delta_x == 0 and delta_y == 0:
                            continue
                        next_y = y_value + delta_y
                        next_x = x_value + delta_x
                        if (
                            0 <= next_y < height
                            and 0 <= next_x < width
                            and binary[next_y, next_x]
                            and not seen[next_y, next_x]
                        ):
                            seen[next_y, next_x] = True
                            stack.append((next_y, next_x))
            components.append(component)
    return sorted(components, key=lambda item: (-int(item.sum()), item.tobytes()))


def materialization_exclusion(
    source: rasterio.io.DatasetReader,
    row: Mapping[str, str],
    input_size: int,
    policy: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Apply the approved raster-edge multipart exclusion rule."""
    clipped = parse_bool(row["crop_clipped_to_raster"], "crop_clipped_to_raster")
    if not clipped:
        return None
    bounds = bounds_from_row(row)
    raw_points = [tuple(point) for point in json.loads(row["polygon_json"])]
    mask = visible_polygon_mask(raw_points, bounds, input_size)
    components = connected_component_masks(mask)
    if len(components) == 1:
        return None
    valid = render_validity(source, bounds, input_size)
    return {
        "sample_id": row["sample_id"],
        "future_split": row["future_split"],
        "source_file": row["source_file"],
        "event": row["event"],
        "label": row["label"],
        "class_id": int(row["class_id"]),
        "building_id": row["building_id"],
        "building_group_id": row["building_group_id"],
        "split_group_id": row["split_group_id"],
        "exclusion_reason": "visible_polygon_disconnected_after_raster_edge_clipping",
        "crop_clipped_to_raster": True,
        "visible_component_count": len(components),
        "visible_component_pixel_counts_json": compact_json(
            [int(component.sum()) for component in components]
        ),
        "visible_component_supervised_pixel_counts_json": compact_json(
            [int(np.logical_and(component, valid).sum()) for component in components]
        ),
        "native_polygon_alpha_invalid_fraction": float(
            row["polygon_alpha_invalid_fraction"]
        ),
        "decision_date": policy["decision_date"],
        "approved_by": policy["approved_by"],
    }


def render_validity(
    source: rasterio.io.DatasetReader, bounds: Bounds, input_size: int
) -> np.ndarray:
    output_width, output_height, offset_x, offset_y = output_geometry(bounds, input_size)
    alpha = source.read(
        alpha_band_index(source),
        window=bounds.window(),
        out_shape=(output_height, output_width),
        resampling=Resampling.nearest,
    )
    valid = np.zeros((input_size, input_size), dtype=bool)
    valid[
        offset_y : offset_y + output_height,
        offset_x : offset_x + output_width,
    ] = alpha > 0
    return valid


def bounds_from_row(row: Mapping[str, str]) -> Bounds:
    bounds = Bounds(
        int(row["crop_min_x"]),
        int(row["crop_min_y"]),
        int(row["crop_max_x"]),
        int(row["crop_max_y"]),
    )
    _require(bounds.width == int(row["crop_width"]), "Crop width changed")
    _require(bounds.height == int(row["crop_height"]), "Crop height changed")
    return bounds


def validate_input_row(row: Mapping[str, str], role: str) -> None:
    _require(row.get("eligibility_status") == "ELIGIBLE", "Only eligible rows may materialize")
    _require(row.get("future_split") == role, "Row role differs from frozen manifest")
    _require(row.get("class_id") in {"0", "1", "2", "3"}, "Invalid class ID")
    _require(not parse_bool(row.get("augmentation_applied", ""), "augmentation_applied"), "Augmentation detected")
    for field in (
        "dark_rgb_validity_used",
        "global_auto_contrast_applied",
        "median_3x3_applied",
    ):
        _require(not parse_bool(row.get(field, ""), field), f"Prohibited processing detected: {field}")
    invalid_fraction = float(row["polygon_alpha_invalid_fraction"])
    _require(0.0 <= invalid_fraction <= 0.5, "An alpha-rejected row entered phase 7")
    _require(row.get("alpha_valid_definition") == "alpha > 0", "Alpha rule changed")
    _require(row.get("alpha_rejection_operator") == ">", "Alpha operator changed")
    _require(float(row.get("alpha_rejection_threshold", "nan")) == 0.5, "Alpha threshold changed")


def materialize_sample(
    source: rasterio.io.DatasetReader,
    row: Mapping[str, str],
    role: str,
    role_directory: str,
    output_root: Path,
    input_size: int,
    sidecar_suffix: str,
) -> dict[str, Any]:
    validate_input_row(row, role)
    sample_id = row["sample_id"]
    bounds = bounds_from_row(row)
    _require(source.width == int(row["raster_width"]), "Raster width changed")
    _require(source.height == int(row["raster_height"]), "Raster height changed")
    raw_points = [tuple(point) for point in json.loads(row["polygon_json"])]
    try:
        points = normalized_polygon(raw_points, bounds, input_size)
    except DatasetBuildError as exc:
        raise DatasetBuildError(f"Sample {sample_id}: {exc}") from exc
    label_text = str(row["class_id"]) + " " + " ".join(
        f"{value:.10f}" for point in points for value in point
    ) + "\n"
    parsed_class, parsed_points = parse_yolo_label(label_text)
    _require(parsed_class == int(row["class_id"]), "Class changed during label rendering")

    image = render_crop(source, bounds, input_size)
    valid = render_validity(source, bounds, input_size)
    _require(image.shape == (input_size, input_size, 3), "Rendered RGB shape is wrong")
    _require(np.all(image[~valid] == 0), "Invalid or padded RGB is not black")
    raw_digest = sha256_bytes(image.tobytes())
    _require(raw_digest == row["exact_hash_sha256"], "Rendered image differs from phase-4 signature")

    image_relative = Path("dataset") / "images" / role_directory / f"{sample_id}.png"
    label_relative = Path("dataset") / "labels" / role_directory / f"{sample_id}.txt"
    validity_relative = Path("dataset") / "validity" / role_directory / f"{sample_id}{sidecar_suffix}"
    image_path = output_root / image_relative
    label_path = output_root / label_relative
    validity_path = output_root / validity_relative
    for path in (image_path, label_path, validity_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image, mode="RGB").save(image_path, format="PNG", compress_level=9)
    label_path.write_text(label_text, encoding="utf-8")
    Image.fromarray(valid.astype(np.uint8) * 255, mode="L").save(
        validity_path, format="PNG", compress_level=9
    )

    polygon_mask = rasterize_polygon(parsed_points, input_size)
    polygon_pixels = int(polygon_mask.sum())
    supervised_pixels = int(np.logical_and(polygon_mask, valid).sum())
    ignored_pixels = polygon_pixels - supervised_pixels
    _require(polygon_pixels > 0, "Polygon mask is empty")
    _require(supervised_pixels > 0, "Polygon contains no supervised pixels")
    xs = [point[0] for point in parsed_points]
    ys = [point[1] for point in parsed_points]
    return {
        "sample_id": sample_id,
        "future_split": role,
        "dataset_role": role_directory,
        "source_file": row["source_file"],
        "event": row["event"],
        "label": row["label"],
        "class_id": int(row["class_id"]),
        "building_id": row["building_id"],
        "building_group_id": row["building_group_id"],
        "split_group_id": row["split_group_id"],
        "image_path": image_relative.as_posix(),
        "label_path": label_relative.as_posix(),
        "validity_path": validity_relative.as_posix(),
        "image_file_sha256": sha256_file(image_path),
        "image_raw_sha256": raw_digest,
        "expected_image_raw_sha256": row["exact_hash_sha256"],
        "label_sha256": sha256_file(label_path),
        "validity_sha256": sha256_file(validity_path),
        "width": input_size,
        "height": input_size,
        "polygon_point_count": len(parsed_points),
        "polygon_area_fraction": polygon_area(parsed_points),
        "box_min_x": min(xs),
        "box_min_y": min(ys),
        "box_max_x": max(xs),
        "box_max_y": max(ys),
        "polygon_mask_pixel_count": polygon_pixels,
        "supervised_polygon_pixel_count": supervised_pixels,
        "ignored_polygon_pixel_count": ignored_pixels,
        "rendered_polygon_invalid_fraction": ignored_pixels / polygon_pixels,
        "valid_pixel_count": int(valid.sum()),
        "valid_pixel_fraction": float(valid.mean()),
        "source_crop_width": bounds.width,
        "source_crop_height": bounds.height,
        "source_crop_clipped_to_raster": parse_bool(row["crop_clipped_to_raster"], "crop_clipped_to_raster"),
        "native_polygon_alpha_invalid_fraction": float(row["polygon_alpha_invalid_fraction"]),
        "augmentation_applied": False,
        "dark_rgb_validity_used": False,
        "global_auto_contrast_applied": False,
        "median_3x3_applied": False,
    }


def write_dataset_yaml(
    dataset_root: Path,
    classes: Sequence[Mapping[str, Any]],
    declared_dataset_root: Path | None = None,
) -> Path:
    path = dataset_root / "dataset.yaml"
    declared_root = declared_dataset_root or dataset_root
    lines = [
        f"path: {declared_root.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        "names:",
    ]
    lines.extend(f"  {item['id']}: {item['name']}" for item in classes)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def validate_materialized_dataset(
    output_root: Path,
    rows: Sequence[Mapping[str, Any]],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    input_size = int(config["materialization"]["input_size"])
    expected_paths: set[Path] = set()
    sample_ids_by_role: dict[str, set[str]] = defaultdict(set)
    building_ids_by_role: dict[str, set[str]] = defaultdict(set)
    building_groups_by_role: dict[str, set[str]] = defaultdict(set)
    split_groups_by_role: dict[str, set[str]] = defaultdict(set)
    source_class_cells: set[tuple[str, str, str]] = set()
    for index, row in enumerate(rows, start=1):
        sample_id = str(row["sample_id"])
        role = str(row["dataset_role"])
        _require(sample_id not in sample_ids_by_role[role], f"Duplicate materialized sample: {sample_id}")
        sample_ids_by_role[role].add(sample_id)
        building_ids_by_role[role].add(str(row["building_id"]))
        building_groups_by_role[role].add(str(row["building_group_id"]))
        split_groups_by_role[role].add(str(row["split_group_id"]))
        source_class_cells.add((role, str(row["source_file"]), str(row["label"])))
        image_path = output_root / str(row["image_path"])
        label_path = output_root / str(row["label_path"])
        validity_path = output_root / str(row["validity_path"])
        expected_paths.update((image_path, label_path, validity_path))
        _require(image_path.is_file(), f"Missing image: {image_path}")
        _require(label_path.is_file(), f"Missing label: {label_path}")
        _require(validity_path.is_file(), f"Missing validity sidecar: {validity_path}")
        _require(sha256_file(image_path) == row["image_file_sha256"], "Image file digest changed")
        _require(sha256_file(label_path) == row["label_sha256"], "Label digest changed")
        _require(sha256_file(validity_path) == row["validity_sha256"], "Validity digest changed")
        with Image.open(image_path) as loaded_image:
            _require(loaded_image.mode == "RGB", "Image mode is not RGB")
            _require(loaded_image.size == (input_size, input_size), "Image size changed")
            rgb = np.asarray(loaded_image)
        with Image.open(validity_path) as loaded_validity:
            _require(loaded_validity.mode == "L", "Validity sidecar mode is not L")
            _require(loaded_validity.size == (input_size, input_size), "Validity size changed")
            validity_values = np.asarray(loaded_validity)
        _require(set(np.unique(validity_values).tolist()).issubset({0, 255}), "Validity is not binary")
        valid = validity_values > 0
        _require(np.all(rgb[~valid] == 0), "Invalid RGB is not black after reopening")
        _require(sha256_bytes(rgb.tobytes()) == row["image_raw_sha256"], "Image pixels changed")
        class_id, points = parse_yolo_label(label_path.read_text(encoding="utf-8"))
        _require(class_id == int(row["class_id"]), "Label class changed")
        mask = rasterize_polygon(points, input_size)
        _require(int(mask.sum()) == int(row["polygon_mask_pixel_count"]), "Polygon mask changed")
        _require(int(np.logical_and(mask, valid).sum()) > 0, "Reopened polygon has no supervision")
        if index % 500 == 0:
            logger.info(f"Validated materialized samples: {index}/{len(rows)}", extra={"flush": True})

    _require(not (sample_ids_by_role["train"] & sample_ids_by_role["val"]), "Samples cross roles")
    _require(
        not (building_ids_by_role["train"] & building_ids_by_role["val"]),
        "Building IDs cross roles",
    )
    _require(
        not (building_groups_by_role["train"] & building_groups_by_role["val"]),
        "Building groups cross roles",
    )
    _require(
        not (split_groups_by_role["train"] & split_groups_by_role["val"]),
        "Split groups cross roles",
    )
    _require(
        len(source_class_cells)
        == config["expected_counts"]["nonempty_role_source_class_cells"],
        "Unexpected role/source/class support",
    )
    dataset_root = output_root / "dataset"
    actual_paths = {
        path
        for directory in ("images", "labels", "validity")
        for path in (dataset_root / directory).rglob("*")
        if path.is_file()
    }
    orphan_paths = sorted(path.relative_to(output_root).as_posix() for path in actual_paths - expected_paths)
    missing_paths = sorted(path.relative_to(output_root).as_posix() for path in expected_paths - actual_paths)
    _require(not orphan_paths, f"Orphan dataset files found: {orphan_paths[:10]}")
    _require(not missing_paths, f"Expected dataset files are missing: {missing_paths[:10]}")
    return {
        "samples_validated_one_by_one": len(rows),
        "images_validated": len(rows),
        "labels_validated": len(rows),
        "validity_sidecars_validated": len(rows),
        "empty_masks": 0,
        "invalid_polygons": 0,
        "orphan_files": 0,
        "missing_files": 0,
        "train_validation_sample_overlap": 0,
        "train_validation_building_id_overlap": 0,
        "train_validation_building_group_overlap": 0,
        "train_validation_split_group_overlap": 0,
        "role_source_class_cells": len(source_class_cells),
    }


def distribution(
    rows: Sequence[Mapping[str, Any]], *fields: str
) -> dict[str, Any]:
    if not fields:
        return {"count": len(rows)}
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row[fields[0]])].append(row)
    return {
        key: distribution(group_rows, *fields[1:])
        for key, group_rows in sorted(grouped.items())
    }


def core_dataset_fingerprint(rows: Sequence[Mapping[str, Any]]) -> str:
    entries: list[dict[str, Any]] = []
    for row in rows:
        for path_field, hash_field in (
            ("image_path", "image_file_sha256"),
            ("label_path", "label_sha256"),
            ("validity_path", "validity_sha256"),
        ):
            entries.append({"path": row[path_field], "sha256": row[hash_field]})
    entries.sort(key=lambda item: str(item["path"]))
    return sha256_bytes(compact_json(entries).encode("utf-8"))


def effective_assignment_fingerprint(
    materialized: Sequence[Mapping[str, Any]],
    exclusions: Sequence[Mapping[str, Any]],
) -> str:
    entries = [
        {
            "sample_id": row["sample_id"],
            "role": row["future_split"],
            "status": "MATERIALIZED",
        }
        for row in materialized
    ]
    entries.extend(
        {
            "sample_id": row["sample_id"],
            "role": row["future_split"],
            "status": "EXCLUDED_AT_MATERIALIZATION",
            "reason": row["exclusion_reason"],
        }
        for row in exclusions
    )
    entries.sort(key=lambda item: str(item["sample_id"]))
    return sha256_bytes(compact_json(entries).encode("utf-8"))


def select_visual_examples(
    rows: Sequence[Mapping[str, Any]], config: Mapping[str, Any], sources: Sequence[str]
) -> list[Mapping[str, Any]]:
    review_role = str(config["visual_review"]["role"])
    selected: list[Mapping[str, Any]] = []
    for source_file in sources:
        for class_spec in config["classes"]:
            candidates = [
                row
                for row in rows
                if row["future_split"] == review_role
                and row["source_file"] == source_file
                and row["label"] == class_spec["name"]
            ]
            _require(candidates, f"No visual-review candidate for {source_file}/{class_spec['name']}")
            areas = [int(row["source_crop_width"]) * int(row["source_crop_height"]) for row in candidates]
            median_area = statistics.median(areas)
            chosen = min(
                candidates,
                key=lambda row: (
                    abs(int(row["source_crop_width"]) * int(row["source_crop_height"]) - median_area),
                    float(row["rendered_polygon_invalid_fraction"]),
                    str(row["sample_id"]),
                ),
            )
            selected.append(dict(chosen))
    _require(len(selected) == int(config["visual_review"]["expected_examples"]), "Wrong review count")
    return selected


def overlay_sample(
    output_root: Path,
    row: Mapping[str, Any],
    class_colors: Mapping[int, tuple[int, int, int]],
    scale: int = 3,
) -> Image.Image:
    with Image.open(output_root / str(row["image_path"])) as source:
        base = source.convert("RGBA")
    with Image.open(output_root / str(row["validity_path"])) as source:
        valid = np.asarray(source) > 0
    _, points = parse_yolo_label((output_root / str(row["label_path"])).read_text(encoding="utf-8"))
    mask = rasterize_polygon(points, base.width)
    color = class_colors[int(row["class_id"])]
    overlay = np.zeros((base.height, base.width, 4), dtype=np.uint8)
    overlay[np.logical_and(mask, valid)] = (*color, 88)
    overlay[np.logical_and(mask, ~valid)] = (255, 0, 255, 150)
    composed = Image.alpha_composite(base, Image.fromarray(overlay, mode="RGBA"))
    draw = ImageDraw.Draw(composed)
    pixel_points = [(point[0] * base.width, point[1] * base.height) for point in points]
    draw.line(pixel_points + [pixel_points[0]], fill=(*color, 255), width=2)
    xs = [point[0] for point in pixel_points]
    ys = [point[1] for point in pixel_points]
    draw.rectangle((min(xs), min(ys), max(xs), max(ys)), outline=(255, 255, 0, 255), width=1)
    return composed.resize((base.width * scale, base.height * scale), PIL_NEAREST)


def write_visual_review(
    output_root: Path,
    selected: Sequence[Mapping[str, Any]],
    config: Mapping[str, Any],
    sources: Sequence[str],
) -> tuple[Path, Path]:
    review_dir = output_root / "visual_review"
    example_dir = review_dir / "examples"
    example_dir.mkdir(parents=True, exist_ok=True)
    class_colors = {
        0: (46, 204, 113),
        1: (52, 152, 219),
        2: (243, 156, 18),
        3: (231, 76, 60),
    }
    rows_by_cell = {(str(row["source_file"]), str(row["label"])): row for row in selected}
    review_rows: list[dict[str, Any]] = []
    scale = 3
    image_size = int(config["materialization"]["input_size"]) * scale
    row_header_width = 340
    tile_width = image_size + 20
    tile_height = image_size + 64
    title_height = 115
    sheet = Image.new(
        "RGB",
        (row_header_width + tile_width * len(config["classes"]), title_height + tile_height * len(sources)),
        "white",
    )
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    draw.text((12, 10), "YOLOv8 UAV phase 7 - deterministic validation examples", fill="black", font=font)
    draw.text(
        (12, 30),
        "Colored fill/outline: target mask | yellow: derived box | magenta: alpha-invalid target pixels",
        fill="black",
        font=font,
    )
    draw.text(
        (12, 50),
        "One VALIDATION example per source/class; selected closest to the cell's median crop area.",
        fill="black",
        font=font,
    )
    draw.text(
        (12, 70),
        "Review question: does each polygon follow the intended building without an obvious empty, "
        "displaced, or malformed target?",
        fill="black",
        font=font,
    )
    for column, class_spec in enumerate(config["classes"]):
        x_value = row_header_width + column * tile_width + 10
        draw.text(
            (x_value, 96),
            f"{class_spec['id']} - {class_spec['name']}",
            fill=class_colors[class_spec["id"]],
            font=font,
        )
    for row_index, source_file in enumerate(sources):
        y_value = title_height + row_index * tile_height
        source_short = source_file.removesuffix(".geo.tif")
        draw.multiline_text(
            (12, y_value + 20), source_short.replace("-", "-\n", 1), fill="black", font=font, spacing=3
        )
        for column, class_spec in enumerate(config["classes"]):
            row = rows_by_cell[(source_file, class_spec["name"])]
            overlay = overlay_sample(output_root, row, class_colors, scale=scale)
            x_value = row_header_width + column * tile_width + 10
            sheet.paste(overlay.convert("RGB"), (x_value, y_value + 8))
            short_id = str(row["sample_id"])[:12]
            draw.text((x_value, y_value + image_size + 14), f"sample {short_id}", fill="black", font=font)
            draw.text(
                (x_value, y_value + image_size + 30),
                f"ignored target: {float(row['rendered_polygon_invalid_fraction']) * 100:.2f}%",
                fill="black",
                font=font,
            )
            example_name = f"{row_index + 1:02d}_{class_spec['id']}_{class_spec['slug']}.png"
            overlay.save(example_dir / example_name, format="PNG", compress_level=9)
            review_rows.append(
                {
                    "source_file": source_file,
                    "event": row["event"],
                    "label": row["label"],
                    "class_id": row["class_id"],
                    "sample_id": row["sample_id"],
                    "future_split": row["future_split"],
                    "source_crop_width": row["source_crop_width"],
                    "source_crop_height": row["source_crop_height"],
                    "rendered_polygon_invalid_fraction": row["rendered_polygon_invalid_fraction"],
                    "selection_rule": config["visual_review"]["selection_rule"],
                    "example_path": (Path("visual_review") / "examples" / example_name).as_posix(),
                }
            )
    sheet_path = review_dir / "representative_overlay_contact_sheet.png"
    sheet.save(sheet_path, format="PNG", compress_level=9)
    manifest_path = review_dir / "visual_review_manifest.csv"
    write_csv(manifest_path, review_rows, list(review_rows[0]))
    return sheet_path, manifest_path


def verify_sources(data_root: Path, source_specs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for source_spec in source_specs:
        path = data_root / str(source_spec["imagery_path"])
        _require(path.is_file(), f"Approved imagery is missing: {source_spec['imagery_path']}")
        _require(
            path.stat().st_size == int(source_spec["imagery_size_bytes"]),
            f"Source size changed: {source_spec['orthomosaic']}",
        )
        actual_hash = sha256_file(path)
        _require(
            actual_hash == source_spec["imagery_sha256"], f"Source hash changed: {source_spec['orthomosaic']}"
        )
        results.append(
            {
                "source_file": source_spec["orthomosaic"],
                "relative_imagery_path": source_spec["imagery_path"],
                "size_bytes": path.stat().st_size,
                "sha256": actual_hash,
                "status": "VERIFIED",
            }
        )
        logger.info(f"Verified source: {source_spec['orthomosaic']}", extra={"flush": True})
    return results


def _materialize_source_rows(role_rows, source_specs, data_root, config, work_root):
    """Render samples by source and return exclusions separately from the retained rows."""
    materialized: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []
    rows_by_source_role: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for role_name, rows in role_rows.items():
        for row in rows:
            rows_by_source_role[(row["source_file"], role_name)].append(row)
    completed = 0
    for source_spec in source_specs:
        source_name = str(source_spec["orthomosaic"])
        imagery_path = data_root / str(source_spec["imagery_path"])
        with rasterio.open(imagery_path) as source:
            alpha_band_index(source)
            for role_name in ("TRAIN", "VALIDATION"):
                role_directory = str(config["roles"][role_name])
                for row in sorted(rows_by_source_role[(source_name, role_name)], key=lambda item: item["sample_id"]):
                    exclusion = materialization_exclusion(
                        source,
                        row,
                        int(config["materialization"]["input_size"]),
                        config["multipart_visible_target_policy"],
                    )
                    if exclusion is not None:
                        exclusions.append(exclusion)
                        continue
                    materialized.append(
                        materialize_sample(
                            source,
                            row,
                            role_name,
                            role_directory,
                            work_root,
                            int(config["materialization"]["input_size"]),
                            str(config["materialization"]["validity_sidecar_suffix"]),
                        )
                    )
                    completed += 1
                    if completed % 250 == 0:
                        logger.info(
                            "Materialized samples: "
                            f"{completed}/{config['expected_counts']['materialized_total']}",
                            extra={"flush": True},
                        )
    _require(
        len(materialized) == config["expected_counts"]["materialized_total"],
        "Materialized count changed",
    )
    _require(
        len(exclusions)
        == config["expected_counts"]["materialization_exclusions"],
        "Materialization exclusion count changed",
    )
    expected_excluded_ids = set(
        config["multipart_visible_target_policy"]["expected_excluded_sample_ids"]
    )
    _require(
        {str(row["sample_id"]) for row in exclusions} == expected_excluded_ids,
        "The automatic exclusion rule selected an unexpected sample",
    )
    materialized.sort(key=lambda row: (str(row["dataset_role"]), str(row["sample_id"])))
    exclusions.sort(key=lambda row: str(row["sample_id"]))
    return (
        exclusions, materialized,
    )


def _audit_materialized_files(work_root, materialized, config, manifest_path, exclusions_path):
    """Check the dataset structure and scan both manifests for reserved-event references."""
    structural_validation = validate_materialized_dataset(work_root, materialized, config)
    _, seal_rules = load_seal(Path(config["final_event_seal"]))
    final_event_audit = audit_manifest(manifest_path, seal_rules)
    exclusion_final_event_audit = audit_manifest(exclusions_path, seal_rules)
    _require(final_event_audit["status"] == "PASS", "Materialized manifest references the final event")
    _require(final_event_audit["sealed_references"] == 0, "Final-event reference found")
    _require(
        exclusion_final_event_audit["status"] == "PASS"
        and exclusion_final_event_audit["sealed_references"] == 0,
        "Materialization exclusions reference the final event",
    )
    final_event_audit["path"] = "materialized_manifest.csv"
    exclusion_final_event_audit["path"] = "materialization_exclusions.csv"
    return (
        exclusion_final_event_audit, final_event_audit,
        structural_validation,
    )


def _load_frozen_inputs(config, data_root):
    """Verify the frozen split and source files before materializing any crops."""
    freeze_config = load_freeze_config(Path(config["split_freeze_config"]))
    freeze_audit = audit_split(freeze_config)
    _require(freeze_audit["status"] == "FROZEN", "Phase-6 split is not frozen")
    _require(
        freeze_audit["combined_manifest_fingerprint_sha256"]
        == config["expected_combined_manifest_fingerprint_sha256"],
        "Frozen manifest fingerprint differs from phase-7 configuration",
    )
    master_config = load_json(Path(config["master_manifest_config"]))
    _require(master_config.get("manifest_id") == config["master_manifest_id"], "Master manifest changed")
    source_specs = list(master_config.get("sources", []))
    _require(len(source_specs) == 5, "Exactly five sources are required")
    source_by_name = {str(item["orthomosaic"]): item for item in source_specs}
    _require(len(source_by_name) == 5, "Source names are not unique")
    source_verification = verify_sources(data_root, source_specs)

    role_rows: dict[str, list[dict[str, str]]] = {}
    for role_name, manifest_key in (("TRAIN", "train"), ("VALIDATION", "validation")):
        manifest_path = Path(freeze_config["manifests"][manifest_key]["path"])
        rows, _fields = read_csv(manifest_path)
        role_rows[role_name] = rows
    _require(
        len(role_rows["TRAIN"]) == config["expected_counts"]["frozen_train"],
        "Frozen train count changed",
    )
    _require(
        len(role_rows["VALIDATION"])
        == config["expected_counts"]["frozen_validation"],
        "Frozen validation count changed",
    )
    return freeze_audit, role_rows, source_specs, source_verification


def _check_render_counts(materialized, config):
    """Verify split sizes and return crop clipping counts and invalid pixel fractions."""
    counts = Counter(str(row["future_split"]) for row in materialized)
    _require(
        counts["TRAIN"] == config["expected_counts"]["materialized_train"],
        "Effective train count changed",
    )
    _require(
        counts["VALIDATION"]
        == config["expected_counts"]["materialized_validation"],
        "Effective validation count changed",
    )
    invalid_fractions = np.asarray(
        [float(row["rendered_polygon_invalid_fraction"]) for row in materialized],
        dtype=np.float64,
    )
    clipped_count = sum(bool(row["source_crop_clipped_to_raster"]) for row in materialized)
    return clipped_count, counts, invalid_fractions


def build_dataset(
    data_root: Path,
    config_path: Path = DEFAULT_CONFIG,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    config = load_config(config_path)
    _require(data_root.is_dir(), f"Data root does not exist: {data_root}")
    _require(not output_dir.exists(), f"Output directory already exists: {output_dir}")
    freeze_audit, role_rows, source_specs, source_verification = _load_frozen_inputs(config, data_root)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output_dir.name}-", dir=output_dir.parent) as temporary:
        work_root = Path(temporary)
        dataset_root = work_root / "dataset"
        for directory in ("images", "labels", "validity"):
            for role_directory in config["roles"].values():
                (dataset_root / directory / role_directory).mkdir(parents=True, exist_ok=True)
        (
            exclusions, materialized,
        ) = _materialize_source_rows(role_rows, source_specs, data_root, config, work_root)
        manifest_path = work_root / "materialized_manifest.csv"
        exclusions_path = work_root / "materialization_exclusions.csv"
        write_csv(manifest_path, materialized, MATERIALIZED_FIELDS)
        write_csv(exclusions_path, exclusions, EXCLUSION_FIELDS)
        dataset_yaml = write_dataset_yaml(
            dataset_root,
            config["classes"],
            output_dir / "dataset",
        )
        (
            exclusion_final_event_audit, final_event_audit,
            structural_validation,
        ) = _audit_materialized_files(work_root, materialized, config, manifest_path, exclusions_path)
        sources = [str(item["orthomosaic"]) for item in source_specs]
        selected = select_visual_examples(materialized, config, sources)
        sheet_path, review_manifest_path = write_visual_review(
            work_root, selected, config, sources
        )
        clipped_count, counts, invalid_fractions = _check_render_counts(materialized, config)
        summary = {
            "dataset_id": config["dataset_id"],
            "protocol_id": config["protocol_id"],
            "split_freeze_id": config["split_freeze_id"],
            "phase": 7,
            "status": "STRUCTURALLY_VALID_VISUAL_REVIEW_PENDING",
            "claim_boundary": config["claim_boundary"],
            "counts": {
                "total": len(materialized),
                "train": counts["TRAIN"],
                "validation": counts["VALIDATION"],
                "images": len(materialized),
                "labels": len(materialized),
                "validity_sidecars": len(materialized),
                "materialization_exclusions": len(exclusions),
                "visual_review_examples": len(selected),
                "effective_train_fraction": counts["TRAIN"] / len(materialized),
                "effective_validation_fraction": counts["VALIDATION"]
                / len(materialized),
            },
            "distribution_by_role_source_class": distribution(
                materialized, "future_split", "source_file", "label"
            ),
            "source_verification": source_verification,
            "frozen_manifest_fingerprint_sha256": freeze_audit[
                "combined_manifest_fingerprint_sha256"
            ],
            "core_dataset_fingerprint_sha256": core_dataset_fingerprint(materialized),
            "effective_assignment_fingerprint_sha256": effective_assignment_fingerprint(
                materialized, exclusions
            ),
            "materialized_manifest_sha256": sha256_file(manifest_path),
            "materialization_exclusions_sha256": sha256_file(exclusions_path),
            "dataset_yaml_sha256": sha256_file(dataset_yaml),
            "visual_review_contact_sheet_sha256": sha256_file(sheet_path),
            "visual_review_manifest_sha256": sha256_file(review_manifest_path),
            "alpha_and_geometry": {
                "source_crops_clipped_to_raster": clipped_count,
                "rows_with_any_rendered_ignored_polygon_pixel": int((invalid_fractions > 0).sum()),
                "mean_rendered_polygon_invalid_fraction": float(invalid_fractions.mean()),
                "maximum_rendered_polygon_invalid_fraction": float(invalid_fractions.max()),
                "empty_masks": 0,
                "invalid_polygons": 0,
            },
            "structural_validation": structural_validation,
            "final_event_audit": final_event_audit,
            "exclusion_final_event_audit": exclusion_final_event_audit,
            "materialization_exclusions": exclusions,
            "checks": {
                "phase6_manifest_fingerprints_match": True,
                "all_five_source_hashes_match": True,
                "all_nonexcluded_rows_materialized": len(materialized)
                == config["expected_counts"]["materialized_total"],
                "approved_exclusion_applied_exactly_once": len(exclusions) == 1,
                "effective_split_remains_approximately_70_30": abs(
                    counts["VALIDATION"] / len(materialized) - 0.30
                )
                < 0.001,
                "every_image_matches_phase4_raw_signature": all(
                    row["image_raw_sha256"] == row["expected_image_raw_sha256"]
                    for row in materialized
                ),
                "all_coordinates_in_range": True,
                "all_images_are_96x96_rgb": True,
                "all_validity_sidecars_are_binary": True,
                "all_invalid_rgb_is_black": True,
                "zero_empty_masks": True,
                "zero_invalid_polygons": True,
                "zero_orphan_files": True,
                "zero_train_validation_sample_overlap": True,
                "zero_train_validation_building_overlap": True,
                "zero_train_validation_group_overlap": True,
                "zero_augmentation": True,
                "rejected_processing_absent": True,
                "zero_final_event_references": True,
                "twenty_visual_review_examples_generated": len(selected) == 20,
            },
            "visual_review": {
                "status": "PENDING_MIGUEL_APPROVAL",
                "role": config["visual_review"]["role"],
                "selection_rule": config["visual_review"]["selection_rule"],
                "contact_sheet": sheet_path.relative_to(work_root).as_posix(),
                "manifest": review_manifest_path.relative_to(work_root).as_posix(),
                "approval_question": (
                    "Confirm that each overlay follows the intended building and that no target is "
                    "empty, displaced, or malformed."
                ),
            },
            "limitations": [
                "Visual approval by Miguel is still required before phase 7 can be marked COMPLETE.",
                "Centered one-building crops do not demonstrate free detection over a complete orthomosaic.",
                "The frozen split supports within-source validation only, not transfer to an unseen "
                "source or hurricane.",
                "The Hurricane Idalia destroyed cell is validation-only and has no training support.",
            ],
            "next_action": (
                "Miguel reviews the 20-example overlay sheet. Do not start phase 8 before explicit "
                "phase-7 approval and a separate request."
            ),
        }
        _require(all(summary["checks"].values()), "A phase-7 structural check failed")
        summary_path = work_root / "summary.json"
        summary_path.write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        Path(temporary).rename(output_dir)
    return summary


def main() -> int:
    args = parse_args()
    summary = build_dataset(args.data_root, args.config, args.output_dir)
    logger.info(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
