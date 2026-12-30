#!/usr/bin/env python3

"""Audit CRASAR polygon alignment and select one practical UAV-P05 buffer.

The default phase is geometry-only. It reads exactly the 207 fixed UAV-P04
TRAIN-30% rows from the leakage-safe tie-break manifest. Internal-test rows,
official-Test files, the reserved final event, and unselected annotation
objects are never decoded.

CRASAR alignment files define vectors from an unadjusted pixel coordinate to
an aligned pixel coordinate. Following the official nearest-adjustment rule,
the vector whose start is closest to a building polygon is applied as a rigid
translation to that polygon. The released adjustment vectors are treated as
development reference annotations, not as an inference-time capability.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from PIL import Image, ImageDraw
from rasterio.enums import Resampling

from uavdamage._logging import get_logger
from uavdamage.experiments.preprocessing import run_uav_p04_classifier_experiment as p04

logger = get_logger(__name__)


EXPERIMENT_ID = "UAV-P05-POLYGON-ALIGNMENT-BUFFER"
CREATED_DATE = "2026-08-01"
SOURCE_REPOSITORY = "CRASAR/CRASAR-U-DROIDs"
SOURCE_REVISION = "c3f5421e1167bb7e88a765e3afa38bebd9898479"
SOURCE_BASE_URL = (
    "https://huggingface.co/datasets/CRASAR/CRASAR-U-DROIDs/resolve/"
    f"{SOURCE_REVISION}/train/annotations/UAS/building_alignment_adjustments"
)
ALIGNMENT_SUBDIRECTORY = Path(
    "train/annotations/UAS/building_alignment_adjustments"
)
ANNOTATION_SUBDIRECTORY = Path(
    "train/annotations/UAS/building_damage_assessment"
)
IMAGERY_SUBDIRECTORY = Path("train/imagery/UAS")
EXPECTED_MANIFEST_ROWS = 538
EXPECTED_AUDIT_ROWS = 207
EXPECTED_EVALUATION_ROWS = 331
EXPECTED_TRAIN_10_ROWS = 69
DIRECT_ADJUSTMENT_TOLERANCE_PIXELS = 2.0
IOU_SUPERSAMPLE = 4
LOSS_AFFECTED_THRESHOLD = 0.01
LOSS_SEVERE_THRESHOLD = 0.10
RECOVERY_TARGET = 0.99
RECOVERY_POPULATION_TARGET = 0.95
CLEAR_RECOVERY_ADVANTAGE = 0.10
VISUAL_SELECTION_SALT = "uav-p05-geometry-visual-v1"

APPROVED_ORTHOMOSAICS = {
    "1001-San-Carlos-Island.geo.tif": p04.EVENT_IAN,
    "20210901-Cocodrie-1.geo.tif": p04.EVENT_IDA,
    "1002-Ft-Myers-Beach-TFD.geo.tif": p04.EVENT_IAN,
    "20210902-LA-DIV-01.geo.tif": p04.EVENT_IDA,
}

EXPECTED_ALIGNMENT_FILES = {
    "1001-San-Carlos-Island.geo.tif": {
        "size_bytes": 4806,
        "sha256": "92ced72cb42077582064a83dc0eff30bbec96463d2078c413e43cd29806b8c60",
        "adjustment_count": 92,
    },
    "1002-Ft-Myers-Beach-TFD.geo.tif": {
        "size_bytes": 12878,
        "sha256": "e16573b84261a71009fc924f7bdf1e9b86b7c39633832fc21545c463ffb2d6bf",
        "adjustment_count": 242,
    },
    "20210901-Cocodrie-1.geo.tif": {
        "size_bytes": 3959,
        "sha256": "c9138a7d368ce3f6901e0c22298b9d0f75cbc1e509deab1628475881324e2402",
        "adjustment_count": 71,
    },
    "20210902-LA-DIV-01.geo.tif": {
        "size_bytes": 6836,
        "sha256": "666e58499da1d2b830f17f4972a3927aa4598fa4e8feb52a759d7e8048ec3849",
        "adjustment_count": 130,
    },
}

GEOMETRY_FIELDS = (
    "polygon_iou",
    "centroid_displacement_pixels",
    "centroid_displacement_bbox_diagonal_fraction",
    "area_change_fraction",
    "edge_displacement_mean_pixels",
    "edge_displacement_max_pixels",
    "corrected_containment_0pct",
    "corrected_outside_0pct_fraction",
    "corrected_containment_5pct",
    "corrected_recovered_5pct_fraction",
    "corrected_containment_10pct",
    "corrected_recovered_10pct_fraction",
    "nearest_adjustment_distance_pixels",
)

CHART_CONTRACT = {
    "question": "How much corrected building area is lost and recovered?",
    "surface": "local static PNG under outputs/local_context",
    "families": ["distribution", "comparison", "recovery benchmark"],
    "data_grain": "one fixed TRAIN-30% building; n=207",
    "palette_policy": "hard two-root cap plus neutrals",
    "non_color_distinction": "direct labels, ordering, and line styles",
    "qa": "inspect exported PNG at original resolution",
}


@dataclass(frozen=True)
class Adjustment:
    index: int
    start_x: float
    start_y: float
    end_x: float
    end_y: float

    @property
    def dx(self) -> float:
        return self.end_x - self.start_x

    @property
    def dy(self) -> float:
        return self.end_y - self.start_y

    @property
    def magnitude(self) -> float:
        return math.hypot(self.dx, self.dy)


@dataclass(frozen=True)
class AuditSample:
    sample_id: str
    building_id: str
    record_index: int
    role: str
    event: str
    orthomosaic: str
    label: str
    class_id: int
    source: str
    points: tuple[tuple[float, float], ...]
    base_bounds: p04.Bounds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the preregistered UAV-P05 polygon alignment audit."
    )
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--local-output-dir", required=True, type=Path)
    parser.add_argument(
        "--scope",
        choices=("train", "all"),
        default="train",
        help="Use 'train' for the preregistered 207-row decision audit.",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized not in {"true", "false"}:
        raise ValueError(f"Expected boolean text, got {value!r}.")
    return normalized == "true"


def load_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    if len(rows) != EXPECTED_MANIFEST_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_MANIFEST_ROWS} UAV-P04 manifest rows, "
            f"found {len(rows)}."
        )
    if any(row.get("official_source_split") != "Train" for row in rows):
        raise ValueError("The manifest contains a non-Train official source row.")
    if {row["orthomosaic"] for row in rows} != set(APPROVED_ORTHOMOSAICS):
        raise ValueError("The manifest does not use exactly four approved sources.")
    if len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate sample IDs exist in the source manifest.")
    if len({row["building_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate building IDs exist in the source manifest.")
    return rows


def validate_manifest_leakage(rows: Sequence[dict[str, str]]) -> dict[str, Any]:
    train_rows = [row for row in rows if row["role"] == "train"]
    eval_rows = [row for row in rows if row["role"] == "evaluation"]
    if len(train_rows) != EXPECTED_AUDIT_ROWS:
        raise ValueError(f"Expected 207 fixed training rows, found {len(train_rows)}.")
    if len(eval_rows) != EXPECTED_EVALUATION_ROWS:
        raise ValueError(f"Expected 331 fixed evaluation rows, found {len(eval_rows)}.")
    overlap_fields = (
        "sample_id",
        "building_id",
        "orthomosaic_group",
        "flight_group",
        "sequence_group",
        "exact_duplicate_group",
        "perceptual_duplicate_group",
    )
    overlaps: dict[str, list[str]] = {}
    for field in overlap_fields:
        overlaps[field] = sorted(
            {row[field] for row in train_rows} & {row[field] for row in eval_rows}
        )
    result = {
        "status": "pass" if not any(overlaps.values()) else "blocked",
        "train_count": len(train_rows),
        "evaluation_count": len(eval_rows),
        "overlap_counts": {field: len(values) for field, values in overlaps.items()},
        "overlap_values": overlaps,
        "internal_test_rows": 0,
        "official_test_rows": 0,
        "final_event_rows": 0,
    }
    if result["status"] != "pass":
        raise RuntimeError(json.dumps(result, indent=2))
    return result


def alignment_path(data_root: Path, orthomosaic: str) -> Path:
    return data_root / ALIGNMENT_SUBDIRECTORY / f"{orthomosaic}.json"


def annotation_path(data_root: Path, orthomosaic: str) -> Path:
    return data_root / ANNOTATION_SUBDIRECTORY / f"{orthomosaic}.json"


def imagery_path(data_root: Path, orthomosaic: str) -> Path:
    return data_root / IMAGERY_SUBDIRECTORY / orthomosaic


def load_and_validate_adjustments(
    data_root: Path,
) -> tuple[dict[str, tuple[Adjustment, ...]], dict[str, Any]]:
    by_source: dict[str, tuple[Adjustment, ...]] = {}
    source_rows: list[dict[str, Any]] = []
    total_size = 0
    for orthomosaic in sorted(APPROVED_ORTHOMOSAICS):
        path = alignment_path(data_root, orthomosaic)
        if not path.is_file():
            raise FileNotFoundError(path)
        expected = EXPECTED_ALIGNMENT_FILES[orthomosaic]
        size = path.stat().st_size
        digest = sha256_file(path)
        if size != expected["size_bytes"] or digest != expected["sha256"]:
            raise ValueError(
                f"Alignment file mismatch for {orthomosaic}: "
                f"size={size}, sha256={digest}."
            )
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError(f"Expected a JSON list in {path}.")
        adjustments: list[Adjustment] = []
        for index, raw in enumerate(payload):
            valid_shape = (
                isinstance(raw, list)
                and len(raw) == 2
                and all(isinstance(point, list) and len(point) == 2 for point in raw)
            )
            if not valid_shape:
                raise ValueError(f"Invalid adjustment {index} in {path}.")
            values = [float(value) for point in raw for value in point]
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f"Non-finite adjustment {index} in {path}.")
            adjustments.append(
                Adjustment(index, values[0], values[1], values[2], values[3])
            )
        if len(adjustments) != expected["adjustment_count"]:
            raise ValueError(
                f"Expected {expected['adjustment_count']} adjustments in {path}, "
                f"found {len(adjustments)}."
            )
        if not adjustments:
            raise ValueError(f"No adjustments exist for {orthomosaic}.")
        by_source[orthomosaic] = tuple(adjustments)
        total_size += size
        source_rows.append(
            {
                "orthomosaic": orthomosaic,
                "event": APPROVED_ORTHOMOSAICS[orthomosaic],
                "relative_path": str(ALIGNMENT_SUBDIRECTORY / path.name),
                "source_url": f"{SOURCE_BASE_URL}/{path.name}",
                "source_revision": SOURCE_REVISION,
                "size_bytes": size,
                "sha256": digest,
                "adjustment_count": len(adjustments),
                "schema_valid": True,
            }
        )
    if total_size >= 50 * 1024 * 1024:
        raise ValueError("Alignment downloads exceed the authorized 50 MB limit.")
    metadata = {
        "repository": SOURCE_REPOSITORY,
        "revision": SOURCE_REVISION,
        "downloaded_date": CREATED_DATE,
        "combined_size_bytes": total_size,
        "authorized_limit_bytes": 50 * 1024 * 1024,
        "files": source_rows,
    }
    return by_source, metadata


def points_from_record(record: dict[str, Any]) -> tuple[tuple[float, float], ...]:
    raw = record.get("pixels")
    if not isinstance(raw, list) or len(raw) < 3:
        raise ValueError("Building polygon must contain at least three points.")
    points = tuple((float(point["x"]), float(point["y"])) for point in raw)
    if not all(math.isfinite(value) for point in points for value in point):
        raise ValueError("Building polygon contains non-finite coordinates.")
    return points


def load_samples(
    rows: Sequence[dict[str, str]], data_root: Path, scope: str
) -> list[AuditSample]:
    selected_rows = [row for row in rows if scope == "all" or row["role"] == "train"]
    requested: dict[str, set[int]] = defaultdict(set)
    for row in selected_rows:
        requested[row["orthomosaic"]].add(int(row["record_index"]))
    selected_annotations = {
        orthomosaic: p04.selected_json_array_records(
            annotation_path(data_root, orthomosaic), indices
        )
        for orthomosaic, indices in requested.items()
    }

    samples: list[AuditSample] = []
    for row in selected_rows:
        orthomosaic = row["orthomosaic"]
        record_index = int(row["record_index"])
        record = selected_annotations[orthomosaic][record_index]
        for field, expected in (
            ("id", row["sample_id"]),
            ("building_id", row["building_id"]),
            ("label", row["label"]),
        ):
            if str(record.get(field)) != expected:
                raise ValueError(
                    f"Manifest/annotation mismatch for {row['sample_id']}: {field}."
                )
        points = points_from_record(record)
        bounds = p04.Bounds(
            int(row["polygon_min_x"]),
            int(row["polygon_min_y"]),
            int(row["polygon_max_x"]),
            int(row["polygon_max_y"]),
        )
        samples.append(
            AuditSample(
                sample_id=row["sample_id"],
                building_id=row["building_id"],
                record_index=record_index,
                role=row["role"],
                event=row["event"],
                orthomosaic=orthomosaic,
                label=row["label"],
                class_id=int(row["class_id"]),
                source=str(record.get("source", "unknown")),
                points=points,
                base_bounds=bounds,
            )
        )
    samples = sorted(samples, key=lambda sample: sample.sample_id)
    if scope == "train" and len(samples) != EXPECTED_AUDIT_ROWS:
        raise ValueError(f"Expected 207 audit samples, found {len(samples)}.")
    return samples


def polygon_without_duplicate_close(
    points: Sequence[tuple[float, float]],
) -> tuple[tuple[float, float], ...]:
    cleaned = tuple(points)
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1]:
        cleaned = cleaned[:-1]
    if len(cleaned) < 3:
        raise ValueError("Polygon has fewer than three distinct vertices.")
    return cleaned


def polygon_area(points: Sequence[tuple[float, float]]) -> float:
    polygon = polygon_without_duplicate_close(points)
    total = 0.0
    for index, (x1, y1) in enumerate(polygon):
        x2, y2 = polygon[(index + 1) % len(polygon)]
        total += x1 * y2 - x2 * y1
    return abs(total) / 2.0


def polygon_centroid(points: Sequence[tuple[float, float]]) -> tuple[float, float]:
    polygon = polygon_without_duplicate_close(points)
    cross_sum = 0.0
    x_sum = 0.0
    y_sum = 0.0
    for index, (x1, y1) in enumerate(polygon):
        x2, y2 = polygon[(index + 1) % len(polygon)]
        cross = x1 * y2 - x2 * y1
        cross_sum += cross
        x_sum += (x1 + x2) * cross
        y_sum += (y1 + y2) * cross
    if abs(cross_sum) < 1e-12:
        return (
            statistics.fmean(point[0] for point in polygon),
            statistics.fmean(point[1] for point in polygon),
        )
    return x_sum / (3.0 * cross_sum), y_sum / (3.0 * cross_sum)


def point_in_polygon(
    point: tuple[float, float], points: Sequence[tuple[float, float]]
) -> bool:
    x, y = point
    polygon = polygon_without_duplicate_close(points)
    inside = False
    previous_x, previous_y = polygon[-1]
    for current_x, current_y in polygon:
        crosses = (current_y > y) != (previous_y > y)
        if crosses:
            intersection_x = (
                (previous_x - current_x)
                * (y - current_y)
                / (previous_y - current_y)
                + current_x
            )
            if x < intersection_x:
                inside = not inside
        previous_x, previous_y = current_x, current_y
    return inside


def point_segment_distance(
    point: tuple[float, float],
    start: tuple[float, float],
    end: tuple[float, float],
) -> float:
    px, py = point
    sx, sy = start
    ex, ey = end
    dx = ex - sx
    dy = ey - sy
    denominator = dx * dx + dy * dy
    if denominator == 0:
        return math.hypot(px - sx, py - sy)
    ratio = max(0.0, min(1.0, ((px - sx) * dx + (py - sy) * dy) / denominator))
    closest_x = sx + ratio * dx
    closest_y = sy + ratio * dy
    return math.hypot(px - closest_x, py - closest_y)


def point_polygon_distance(
    point: tuple[float, float], points: Sequence[tuple[float, float]]
) -> float:
    if point_in_polygon(point, points):
        return 0.0
    polygon = polygon_without_duplicate_close(points)
    return min(
        point_segment_distance(point, polygon[index], polygon[(index + 1) % len(polygon)])
        for index in range(len(polygon))
    )


def choose_nearest_adjustment(
    points: Sequence[tuple[float, float]], adjustments: Sequence[Adjustment]
) -> tuple[Adjustment, float, bool]:
    if not adjustments:
        raise ValueError("At least one adjustment is required.")
    ranked = sorted(
        (
            (
                point_polygon_distance((item.start_x, item.start_y), points),
                item.index,
                item,
            )
            for item in adjustments
        ),
        key=lambda row: (row[0], row[1]),
    )
    distance, _, selected = ranked[0]
    direct = distance <= DIRECT_ADJUSTMENT_TOLERANCE_PIXELS
    return selected, distance, direct


def translate_polygon(
    points: Sequence[tuple[float, float]], dx: float, dy: float
) -> tuple[tuple[float, float], ...]:
    return tuple((x + dx, y + dy) for x, y in points)


def clip_polygon_to_rect(
    points: Sequence[tuple[float, float]],
    rect: tuple[float, float, float, float],
) -> tuple[tuple[float, float], ...]:
    min_x, min_y, max_x, max_y = rect
    polygon = list(polygon_without_duplicate_close(points))

    def clip(
        vertices: list[tuple[float, float]],
        inside: Any,
        intersection: Any,
    ) -> list[tuple[float, float]]:
        if not vertices:
            return []
        output: list[tuple[float, float]] = []
        previous = vertices[-1]
        previous_inside = inside(previous)
        for current in vertices:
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

    def vertical_intersection(
        start: tuple[float, float], end: tuple[float, float], x_value: float
    ) -> tuple[float, float]:
        if end[0] == start[0]:
            return x_value, start[1]
        ratio = (x_value - start[0]) / (end[0] - start[0])
        return x_value, start[1] + ratio * (end[1] - start[1])

    def horizontal_intersection(
        start: tuple[float, float], end: tuple[float, float], y_value: float
    ) -> tuple[float, float]:
        if end[1] == start[1]:
            return start[0], y_value
        ratio = (y_value - start[1]) / (end[1] - start[1])
        return start[0] + ratio * (end[0] - start[0]), y_value

    polygon = clip(
        polygon,
        lambda point: point[0] >= min_x,
        lambda start, end: vertical_intersection(start, end, min_x),
    )
    polygon = clip(
        polygon,
        lambda point: point[0] <= max_x,
        lambda start, end: vertical_intersection(start, end, max_x),
    )
    polygon = clip(
        polygon,
        lambda point: point[1] >= min_y,
        lambda start, end: horizontal_intersection(start, end, min_y),
    )
    polygon = clip(
        polygon,
        lambda point: point[1] <= max_y,
        lambda start, end: horizontal_intersection(start, end, max_y),
    )
    return tuple(polygon)


def polygon_containment_in_bounds(
    points: Sequence[tuple[float, float]], bounds: p04.Bounds
) -> float:
    area = polygon_area(points)
    if area <= 0:
        raise ValueError("Polygon area must be positive.")
    clipped = clip_polygon_to_rect(
        points,
        (
            float(bounds.min_x),
            float(bounds.min_y),
            float(bounds.max_x + 1),
            float(bounds.max_y + 1),
        ),
    )
    clipped_area = polygon_area(clipped) if len(clipped) >= 3 else 0.0
    return max(0.0, min(1.0, clipped_area / area))


def approximate_polygon_iou(
    left: Sequence[tuple[float, float]],
    right: Sequence[tuple[float, float]],
    supersample: int = IOU_SUPERSAMPLE,
) -> float:
    if supersample < 1:
        raise ValueError("supersample must be positive.")
    all_points = [*left, *right]
    min_x = math.floor(min(point[0] for point in all_points)) - 1
    min_y = math.floor(min(point[1] for point in all_points)) - 1
    max_x = math.ceil(max(point[0] for point in all_points)) + 1
    max_y = math.ceil(max(point[1] for point in all_points)) + 1
    width = max(1, int((max_x - min_x) * supersample + 1))
    height = max(1, int((max_y - min_y) * supersample + 1))

    def mask(points: Sequence[tuple[float, float]]) -> np.ndarray:
        image = Image.new("1", (width, height), 0)
        coordinates = [
            (
                int(round((x - min_x) * supersample)),
                int(round((y - min_y) * supersample)),
            )
            for x, y in polygon_without_duplicate_close(points)
        ]
        ImageDraw.Draw(image).polygon(coordinates, fill=1)
        return np.asarray(image, dtype=bool)

    left_mask = mask(left)
    right_mask = mask(right)
    union = int(np.logical_or(left_mask, right_mask).sum())
    if union == 0:
        raise ValueError("Polygon union contains no rasterized pixels.")
    return float(np.logical_and(left_mask, right_mask).sum() / union)


def sample_polygon_boundary(
    points: Sequence[tuple[float, float]], step: float = 2.0
) -> np.ndarray:
    polygon = polygon_without_duplicate_close(points)
    samples: list[tuple[float, float]] = []
    for index, start in enumerate(polygon):
        end = polygon[(index + 1) % len(polygon)]
        length = math.hypot(end[0] - start[0], end[1] - start[1])
        count = max(1, int(math.ceil(length / step)))
        for offset in range(count):
            ratio = offset / count
            samples.append(
                (
                    start[0] + ratio * (end[0] - start[0]),
                    start[1] + ratio * (end[1] - start[1]),
                )
            )
    return np.asarray(samples, dtype=np.float64)


def boundary_distance_summary(
    left: Sequence[tuple[float, float]], right: Sequence[tuple[float, float]]
) -> tuple[float, float]:
    left_samples = sample_polygon_boundary(left)
    right_samples = sample_polygon_boundary(right)

    def nearest(source: np.ndarray, target: np.ndarray) -> np.ndarray:
        distances: list[np.ndarray] = []
        for start in range(0, len(source), 256):
            chunk = source[start : start + 256]
            squared = np.sum((chunk[:, None, :] - target[None, :, :]) ** 2, axis=2)
            distances.append(np.sqrt(np.min(squared, axis=1)))
        return np.concatenate(distances)

    left_to_right = nearest(left_samples, right_samples)
    right_to_left = nearest(right_samples, left_samples)
    combined = np.concatenate([left_to_right, right_to_left])
    return float(combined.mean()), float(combined.max())


def expanded_bounds(
    bounds: p04.Bounds,
    fraction: float,
    width: int,
    height: int,
) -> p04.Bounds:
    return p04.expand_bounds(bounds, fraction, width, height)


def analyze_sample(
    sample: AuditSample,
    adjustments: Sequence[Adjustment],
    raster_width: int,
    raster_height: int,
) -> tuple[dict[str, Any], tuple[tuple[float, float], ...]]:
    original = polygon_without_duplicate_close(sample.points)
    original_area = polygon_area(original)
    if original_area <= 0:
        raise ValueError(f"Empty polygon area for {sample.sample_id}.")
    adjustment, adjustment_distance, direct = choose_nearest_adjustment(
        original, adjustments
    )
    corrected = translate_polygon(original, adjustment.dx, adjustment.dy)
    corrected_area = polygon_area(corrected)
    original_centroid = polygon_centroid(original)
    corrected_centroid = polygon_centroid(corrected)
    centroid_displacement = math.hypot(
        corrected_centroid[0] - original_centroid[0],
        corrected_centroid[1] - original_centroid[1],
    )
    bbox_diagonal = math.hypot(sample.base_bounds.width, sample.base_bounds.height)
    edge_mean, edge_max = boundary_distance_summary(original, corrected)
    bounds_5 = expanded_bounds(
        sample.base_bounds, 0.05, raster_width, raster_height
    )
    bounds_10 = expanded_bounds(
        sample.base_bounds, 0.10, raster_width, raster_height
    )
    containment_0 = polygon_containment_in_bounds(corrected, sample.base_bounds)
    containment_5 = polygon_containment_in_bounds(corrected, bounds_5)
    containment_10 = polygon_containment_in_bounds(corrected, bounds_10)
    outside_0 = 1.0 - containment_0
    row = {
        "sample_id": sample.sample_id,
        "building_id": sample.building_id,
        "record_index": sample.record_index,
        "role": sample.role,
        "event": sample.event,
        "orthomosaic": sample.orthomosaic,
        "label": sample.label,
        "class_id": sample.class_id,
        "polygon_source": sample.source,
        "correction_available": True,
        "correction_mode": "direct" if direct else "nearest_vector_inferred",
        "direct_adjustment": direct,
        "adjustment_index": adjustment.index,
        "adjustment_dx_pixels": adjustment.dx,
        "adjustment_dy_pixels": adjustment.dy,
        "adjustment_magnitude_pixels": adjustment.magnitude,
        "nearest_adjustment_distance_pixels": adjustment_distance,
        "original_polygon_area_pixels2": original_area,
        "corrected_polygon_area_pixels2": corrected_area,
        "polygon_iou": approximate_polygon_iou(original, corrected),
        "centroid_displacement_pixels": centroid_displacement,
        "centroid_displacement_bbox_diagonal_fraction": centroid_displacement
        / bbox_diagonal,
        "area_change_fraction": (corrected_area - original_area) / original_area,
        "edge_displacement_mean_pixels": edge_mean,
        "edge_displacement_max_pixels": edge_max,
        "corrected_containment_0pct": containment_0,
        "corrected_outside_0pct_fraction": outside_0,
        "corrected_containment_5pct": containment_5,
        "corrected_recovered_5pct_fraction": containment_5 - containment_0,
        "corrected_containment_10pct": containment_10,
        "corrected_recovered_10pct_fraction": containment_10 - containment_0,
        "affected_gt_1pct": outside_0 > LOSS_AFFECTED_THRESHOLD,
        "severe_gt_10pct": outside_0 > LOSS_SEVERE_THRESHOLD,
        "recovered_5pct_ge_99pct": containment_5 >= RECOVERY_TARGET,
        "recovered_10pct_ge_99pct": containment_10 >= RECOVERY_TARGET,
        "base_min_x": sample.base_bounds.min_x,
        "base_min_y": sample.base_bounds.min_y,
        "base_max_x": sample.base_bounds.max_x,
        "base_max_y": sample.base_bounds.max_y,
        "buffer_5_min_x": bounds_5.min_x,
        "buffer_5_min_y": bounds_5.min_y,
        "buffer_5_max_x": bounds_5.max_x,
        "buffer_5_max_y": bounds_5.max_y,
        "buffer_10_min_x": bounds_10.min_x,
        "buffer_10_min_y": bounds_10.min_y,
        "buffer_10_max_x": bounds_10.max_x,
        "buffer_10_max_y": bounds_10.max_y,
    }
    return row, corrected


def percentile(values: Sequence[float], quantile: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=np.float64), quantile))


def summarize_group(
    rows: Sequence[dict[str, Any]], group_type: str, group_value: str
) -> dict[str, Any]:
    count = len(rows)
    affected = [row for row in rows if row["affected_gt_1pct"]]
    severe = [row for row in rows if row["severe_gt_10pct"]]
    direct = [row for row in rows if row["direct_adjustment"]]
    summary: dict[str, Any] = {
        "group_type": group_type,
        "group_value": group_value,
        "sample_count": count,
        "affected_gt_1pct_count": len(affected),
        "affected_gt_1pct_fraction": len(affected) / count,
        "severe_gt_10pct_count": len(severe),
        "severe_gt_10pct_fraction": len(severe) / count,
        "direct_adjustment_count": len(direct),
        "direct_adjustment_fraction": len(direct) / count,
        "correction_available_count": sum(row["correction_available"] for row in rows),
        "correction_available_fraction": statistics.fmean(
            float(row["correction_available"]) for row in rows
        ),
        "affected_recovered_5pct_count": sum(
            row["recovered_5pct_ge_99pct"] for row in affected
        ),
        "affected_recovered_10pct_count": sum(
            row["recovered_10pct_ge_99pct"] for row in affected
        ),
        "affected_recovered_5pct_fraction": (
            statistics.fmean(float(row["recovered_5pct_ge_99pct"]) for row in affected)
            if affected
            else 1.0
        ),
        "affected_recovered_10pct_fraction": (
            statistics.fmean(float(row["recovered_10pct_ge_99pct"]) for row in affected)
            if affected
            else 1.0
        ),
    }
    for field in GEOMETRY_FIELDS:
        values = [float(row[field]) for row in rows]
        summary[f"{field}_mean"] = statistics.fmean(values)
        summary[f"{field}_median"] = statistics.median(values)
        summary[f"{field}_p05"] = percentile(values, 0.05)
        summary[f"{field}_p95"] = percentile(values, 0.95)
        summary[f"{field}_min"] = min(values)
        summary[f"{field}_max"] = max(values)
    return summary


def aggregate_geometry(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: list[tuple[str, str, list[dict[str, Any]]]] = [
        ("overall", "all", list(rows))
    ]
    for field, group_type in (
        ("orthomosaic", "orthomosaic"),
        ("event", "event"),
        ("label", "damage_class"),
        ("correction_mode", "correction_availability"),
        ("polygon_source", "polygon_source"),
    ):
        values: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            values[str(row[field])].append(row)
        groups.extend((group_type, value, selected) for value, selected in sorted(values.items()))
    return [summarize_group(selected, group_type, value) for group_type, value, selected in groups]


def material_problem_gate(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if len(rows) != EXPECTED_AUDIT_ROWS:
        raise ValueError("The materiality gate requires exactly 207 training rows.")
    affected_fraction = statistics.fmean(float(row["affected_gt_1pct"]) for row in rows)
    severe_fraction = statistics.fmean(float(row["severe_gt_10pct"]) for row in rows)
    minority: dict[str, dict[str, Any]] = {}
    for label in ("major damage", "destroyed"):
        selected = [row for row in rows if row["label"] == label]
        minority[label] = {
            "count": len(selected),
            "affected_gt_1pct_count": sum(row["affected_gt_1pct"] for row in selected),
            "affected_gt_1pct_fraction": statistics.fmean(
                float(row["affected_gt_1pct"]) for row in selected
            ),
        }
    conditions = {
        "at_least_10pct_lose_gt_1pct": affected_fraction >= 0.10,
        "at_least_5pct_lose_gt_10pct": severe_fraction >= 0.05,
        "major_at_least_10pct_lose_gt_1pct": minority["major damage"][
            "affected_gt_1pct_fraction"
        ]
        >= 0.10,
        "destroyed_at_least_10pct_lose_gt_1pct": minority["destroyed"][
            "affected_gt_1pct_fraction"
        ]
        >= 0.10,
    }
    return {
        "material_problem": any(conditions.values()),
        "conditions": conditions,
        "overall_affected_gt_1pct_fraction": affected_fraction,
        "overall_severe_gt_10pct_fraction": severe_fraction,
        "minority_classes": minority,
    }


def select_practical_buffer(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    affected = [row for row in rows if row["affected_gt_1pct"]]
    if not affected:
        return {
            "selected_buffer_fraction": None,
            "selected_variant": None,
            "reason": "No building exceeds the preregistered 1% crop-loss threshold.",
            "affected_count": 0,
            "recovery_5pct_fraction": 1.0,
            "recovery_10pct_fraction": 1.0,
        }
    recovery_5 = statistics.fmean(
        float(row["recovered_5pct_ge_99pct"]) for row in affected
    )
    recovery_10 = statistics.fmean(
        float(row["recovered_10pct_ge_99pct"]) for row in affected
    )
    if recovery_5 >= RECOVERY_POPULATION_TARGET:
        selected = 0.05
        reason = "5% meets the 99%-area recovery target for at least 95% of affected buildings."
    elif recovery_10 >= RECOVERY_POPULATION_TARGET:
        selected = 0.10
        reason = "5% misses the target and 10% meets it."
    elif recovery_10 - recovery_5 >= CLEAR_RECOVERY_ADVANTAGE:
        selected = 0.10
        reason = "Neither reaches 95%, but 10% has at least a 10-point recovery advantage."
    else:
        selected = None
        reason = "Neither buffer is adequate and 10% lacks a clear recovery advantage."
    return {
        "selected_buffer_fraction": selected,
        "selected_variant": (
            f"original_buffer_{int(selected * 100)}pct" if selected is not None else None
        ),
        "reason": reason,
        "affected_count": len(affected),
        "recovery_5pct_fraction": recovery_5,
        "recovery_10pct_fraction": recovery_10,
        "recovery_target_per_building": RECOVERY_TARGET,
        "population_target": RECOVERY_POPULATION_TARGET,
        "clear_advantage_threshold": CLEAR_RECOVERY_ADVANTAGE,
    }


def deterministic_score(sample_id: str, reason: str) -> str:
    value = f"{VISUAL_SELECTION_SALT}:{reason}:{sample_id}"
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def select_visual_samples(rows: Sequence[dict[str, Any]], limit: int = 8) -> list[dict[str, Any]]:
    categories: list[tuple[str, Any, Any]] = [
        (
            "well_aligned",
            lambda row: row["corrected_outside_0pct_fraction"] <= 0.01,
            lambda row: (row["centroid_displacement_pixels"], deterministic_score(row["sample_id"], "well")),
        ),
        (
            "moderate_loss",
            lambda row: 0.01 < row["corrected_outside_0pct_fraction"] <= 0.10,
            lambda row: (
                -row["corrected_outside_0pct_fraction"],
                deterministic_score(row["sample_id"], "moderate"),
            ),
        ),
        (
            "severe_loss",
            lambda row: row["corrected_outside_0pct_fraction"] > 0.10,
            lambda row: (
                -row["corrected_outside_0pct_fraction"],
                deterministic_score(row["sample_id"], "severe"),
            ),
        ),
        (
            "five_percent_sufficient",
            lambda row: row["affected_gt_1pct"] and row["recovered_5pct_ge_99pct"],
            lambda row: (
                -row["corrected_outside_0pct_fraction"],
                deterministic_score(row["sample_id"], "five"),
            ),
        ),
        (
            "ten_percent_needed",
            lambda row: (not row["recovered_5pct_ge_99pct"]) and row["recovered_10pct_ge_99pct"],
            lambda row: (-row["corrected_outside_0pct_fraction"], deterministic_score(row["sample_id"], "ten")),
        ),
        (
            "ten_percent_insufficient",
            lambda row: not row["recovered_10pct_ge_99pct"],
            lambda row: (
                -row["corrected_outside_0pct_fraction"],
                deterministic_score(row["sample_id"], "insufficient"),
            ),
        ),
    ]
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    for reason, predicate, key in categories:
        candidates = [row for row in rows if predicate(row) and row["sample_id"] not in selected_ids]
        if not candidates:
            continue
        chosen = sorted(candidates, key=key)[0]
        selected.append({**chosen, "selection_reason": reason})
        selected_ids.add(chosen["sample_id"])
        if len(selected) == limit:
            return selected

    uncovered_events = set(APPROVED_ORTHOMOSAICS.values()) - {row["event"] for row in selected}
    uncovered_labels = set(p04.LABELS) - {row["label"] for row in selected}
    remaining = sorted(
        (row for row in rows if row["sample_id"] not in selected_ids),
        key=lambda row: deterministic_score(row["sample_id"], "coverage"),
    )
    while len(selected) < limit and remaining:
        preferred = [
            row for row in remaining if row["event"] in uncovered_events or row["label"] in uncovered_labels
        ]
        chosen = preferred[0] if preferred else remaining[0]
        selected.append({**chosen, "selection_reason": "event_class_coverage"})
        selected_ids.add(chosen["sample_id"])
        uncovered_events.discard(chosen["event"])
        uncovered_labels.discard(chosen["label"])
        remaining = [row for row in remaining if row["sample_id"] != chosen["sample_id"]]
    return selected


def bounds_from_row(row: dict[str, Any], prefix: str) -> p04.Bounds:
    return p04.Bounds(
        int(row[f"{prefix}_min_x"]),
        int(row[f"{prefix}_min_y"]),
        int(row[f"{prefix}_max_x"]),
        int(row[f"{prefix}_max_y"]),
    )


def bounds_from_polygon(points: Sequence[tuple[float, float]]) -> p04.Bounds:
    return p04.Bounds(
        math.floor(min(point[0] for point in points)),
        math.floor(min(point[1] for point in points)),
        math.ceil(max(point[0] for point in points)),
        math.ceil(max(point[1] for point in points)),
    )


def render_crop_tile(
    source: rasterio.io.DatasetReader,
    bounds: p04.Bounds,
    original: Sequence[tuple[float, float]],
    corrected: Sequence[tuple[float, float]],
    tile_size: int = 192,
) -> np.ndarray:
    side = max(bounds.width, bounds.height)
    output_width = max(1, int(round(tile_size * bounds.width / side)))
    output_height = max(1, int(round(tile_size * bounds.height / side)))
    rgb = source.read(
        [1, 2, 3],
        window=bounds.window(),
        out_shape=(3, output_height, output_width),
        resampling=Resampling.bilinear,
    ).transpose(1, 2, 0)
    alpha = source.read(
        p04.alpha_band_index(source),
        window=bounds.window(),
        out_shape=(output_height, output_width),
        resampling=Resampling.nearest,
    )
    rgb = np.asarray(rgb, dtype=np.uint8)
    rgb[alpha == 0] = 0
    canvas = Image.new("RGB", (tile_size, tile_size), (0, 0, 0))
    offset_x = (tile_size - output_width) // 2
    offset_y = (tile_size - output_height) // 2
    canvas.paste(Image.fromarray(rgb), (offset_x, offset_y))
    draw = ImageDraw.Draw(canvas)

    def coordinates(points: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
        return [
            (
                offset_x + (x - bounds.min_x) * output_width / bounds.width,
                offset_y + (y - bounds.min_y) * output_height / bounds.height,
            )
            for x, y in polygon_without_duplicate_close(points)
        ]

    original_coords = coordinates(original)
    corrected_coords = coordinates(corrected)
    draw.line([*original_coords, original_coords[0]], fill=(224, 112, 67), width=2)
    draw.line([*corrected_coords, corrected_coords[0]], fill=(47, 92, 143), width=2)
    return np.asarray(canvas)


def create_visual_comparison(
    path: Path,
    selected_rows: Sequence[dict[str, Any]],
    samples_by_id: dict[str, AuditSample],
    corrected_by_id: dict[str, tuple[tuple[float, float], ...]],
    image_paths: dict[str, Path],
) -> None:
    columns = ("Original 0%", "Corrected 0% (reference)", "Original +5%", "Original +10%")
    sources = {name: rasterio.open(source_path) for name, source_path in image_paths.items()}
    figure, axes = plt.subplots(
        len(selected_rows), 4, figsize=(12.8, 3.0 * len(selected_rows)), squeeze=False
    )
    try:
        for row_index, row in enumerate(selected_rows):
            sample = samples_by_id[row["sample_id"]]
            corrected = corrected_by_id[row["sample_id"]]
            bounds = (
                bounds_from_row(row, "base"),
                bounds_from_polygon(corrected),
                bounds_from_row(row, "buffer_5"),
                bounds_from_row(row, "buffer_10"),
            )
            source = sources[sample.orthomosaic]
            for column_index, (title, crop_bounds) in enumerate(zip(columns, bounds)):
                axis = axes[row_index, column_index]
                axis.imshow(
                    render_crop_tile(source, crop_bounds, sample.points, corrected),
                    interpolation="nearest",
                )
                axis.set_xticks([])
                axis.set_yticks([])
                if row_index == 0:
                    axis.set_title(title, fontsize=10, color="#202124")
            axes[row_index, 0].set_ylabel(
                f"{sample.event.replace('Hurricane ', '')} | {sample.label}\n"
                f"{row['selection_reason'].replace('_', ' ')} | "
                f"loss {100 * row['corrected_outside_0pct_fraction']:.1f}%",
                fontsize=8,
                color="#202124",
            )
    finally:
        for source in sources.values():
            source.close()
    figure.suptitle(
        "UAV-P05 polygon alignment and crop comparison",
        fontsize=15,
        color="#202124",
        y=0.995,
    )
    figure.text(
        0.5,
        0.002,
        "Orange = released/original polygon; blue = CRASAR-corrected polygon. "
        "Same deterministic buildings in every column.",
        ha="center",
        fontsize=9,
        color="#4b5563",
    )
    figure.tight_layout(rect=(0.04, 0.015, 1, 0.99))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def create_metric_figure(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    blue = "#35618f"
    gold = "#c28b2c"
    ink = "#202124"
    grid = "#d8dde3"
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.7))

    axis = axes[0]
    loss_values = np.asarray(
        [100 * row["corrected_outside_0pct_fraction"] for row in rows], dtype=float
    )
    axis.hist(loss_values, bins=20, color=blue, edgecolor="#24496e", linewidth=0.8)
    axis.axvline(1.0, color=gold, linestyle="--", linewidth=1.5, label="1% affected threshold")
    axis.set_title("Corrected area outside 0% crop", color=ink)
    axis.set_xlabel("Corrected polygon area outside (%)")
    axis.set_ylabel("Buildings")
    axis.legend(frameon=False, fontsize=8)

    axis = axes[1]
    labels = list(p04.LABELS)
    rates = [
        100
        * statistics.fmean(
            float(row["affected_gt_1pct"]) for row in rows if row["label"] == label
        )
        for label in labels
    ]
    positions = np.arange(len(labels))
    axis.barh(positions, rates, color=blue, edgecolor="#24496e")
    axis.set_yticks(positions, [label.title() for label in labels])
    axis.invert_yaxis()
    axis.set_xlim(0, 100)
    axis.set_title("Affected buildings by damage class", color=ink)
    axis.set_xlabel("Buildings with >1% area outside (%)")
    for position, value in zip(positions, rates):
        axis.text(value + 1, position, f"{value:.1f}%", va="center", fontsize=8)

    axis = axes[2]
    affected = [row for row in rows if row["affected_gt_1pct"]]
    recoveries = [
        100
        * statistics.fmean(
            float(row[field]) for row in affected
        )
        if affected
        else 100.0
        for field in ("recovered_5pct_ge_99pct", "recovered_10pct_ge_99pct")
    ]
    axis.bar(["5%", "10%"], recoveries, color=[blue, gold], edgecolor="#4b5563")
    axis.axhline(95, color=ink, linestyle="--", linewidth=1.2, label="95% population target")
    axis.set_ylim(0, 105)
    axis.set_title("Affected buildings recovered", color=ink)
    axis.set_ylabel("Buildings with at least 99% area retained (%)")
    axis.legend(frameon=False, fontsize=8)
    for position, value in enumerate(recoveries):
        axis.text(position, value + 2, f"{value:.1f}%", ha="center", fontsize=9)

    for axis in axes:
        axis.grid(axis="y", color=grid, linewidth=0.7, alpha=0.8)
        axis.set_axisbelow(True)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    figure.suptitle("UAV-P05 geometric audit", fontsize=15, color=ink)
    figure.text(
        0.5,
        0.01,
        "Fixed UAV-P04 TRAIN-30% buildings (n=207); official CRASAR nearest-vector corrections.",
        ha="center",
        fontsize=9,
        color="#4b5563",
    )
    figure.tight_layout(rect=(0, 0.04, 1, 0.94))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    return value


def validate_artifacts(
    metrics: Sequence[dict[str, Any]],
    summaries: Sequence[dict[str, Any]],
    source_metadata: dict[str, Any],
    visual_rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    sample_ids = [row["sample_id"] for row in metrics]
    overall_rows = [
        row
        for row in summaries
        if row["group_type"] == "overall" and row["group_value"] == "all"
    ]
    checks = {
        "exact_207_geometry_rows": len(metrics) == EXPECTED_AUDIT_ROWS,
        "unique_sample_ids": len(sample_ids) == len(set(sample_ids)),
        "only_train_role": all(row["role"] == "train" for row in metrics),
        "two_training_orthomosaics": {row["orthomosaic"] for row in metrics}
        == {
            "1001-San-Carlos-Island.geo.tif",
            "20210901-Cocodrie-1.geo.tif",
        },
        "both_development_events": {row["event"] for row in metrics}
        == {p04.EVENT_IAN, p04.EVENT_IDA},
        "all_four_damage_classes": {row["label"] for row in metrics}
        == set(p04.LABELS),
        "all_corrections_available": all(row["correction_available"] for row in metrics),
        "geometry_values_finite": all(
            math.isfinite(float(row[field]))
            for row in metrics
            for field in GEOMETRY_FIELDS
        ),
        "geometry_fractions_bounded": all(
            0.0 <= float(row[field]) <= 1.0
            for row in metrics
            for field in (
                "polygon_iou",
                "corrected_containment_0pct",
                "corrected_outside_0pct_fraction",
                "corrected_containment_5pct",
                "corrected_containment_10pct",
            )
        ),
        "one_overall_summary": len(overall_rows) == 1,
        "four_verified_adjustment_files": len(source_metadata["files"]) == 4
        and all(row["schema_valid"] for row in source_metadata["files"]),
        "downloads_under_50mb": source_metadata["combined_size_bytes"]
        < source_metadata["authorized_limit_bytes"],
        "deterministic_visual_ids_unique": len({row["sample_id"] for row in visual_rows})
        == len(visual_rows),
    }
    result = {
        "status": "pass" if all(checks.values()) else "blocked",
        "checks": checks,
        "counts": {
            "geometry_rows": len(metrics),
            "summary_rows": len(summaries),
            "visual_rows": len(visual_rows),
            "alignment_files": len(source_metadata["files"]),
        },
    }
    if result["status"] != "pass":
        raise RuntimeError(json.dumps(result, indent=2))
    return result


def _write_summary(
    *,
    decision, audit_conclusion, classifier_permitted, metric_rows, source_metadata, gate,
    buffer_selection, summary_rows, leakage_audit, artifact_validation, visual_comparison,
    metric_figure, visual_rows, start, args,
):
    """Persist the experiment decision together with the evidence needed to interpret it."""
    summary = {
        "experiment_id": EXPERIMENT_ID,
        "created_date": CREATED_DATE,
        "phase": "geometry_audit",
        "status": "complete",
        "decision": decision,
        "audit_conclusion": audit_conclusion,
        "classifier_permitted": classifier_permitted,
        "scope": {
            "manifest": "UAV-P04 fixed tie-break manifest",
            "audit_role": "train",
            "audit_count": len(metric_rows),
            "train_10pct_count_reserved_for_classifier": EXPECTED_TRAIN_10_ROWS,
            "train_20pct_removed_before_results": True,
            "train_30pct_count": EXPECTED_AUDIT_ROWS,
            "fixed_evaluation_count_reserved_for_classifier": EXPECTED_EVALUATION_ROWS,
            "official_partition": "Train only",
            "events": sorted({row["event"] for row in metric_rows}),
            "orthomosaics": sorted({row["orthomosaic"] for row in metric_rows}),
        },
        "method": {
            "released_polygon_state": "unadjusted coordinates in building_damage_assessment pixels",
            "correction_rule": "translate each polygon by the adjustment whose start is nearest to the polygon",
            "adjustment_direction": "first point (unadjusted) to second point (aligned)",
            "direct_adjustment_tolerance_pixels": DIRECT_ADJUSTMENT_TOLERANCE_PIXELS,
            "polygon_iou": f"deterministic {IOU_SUPERSAMPLE}x supersampled raster approximation",
            "containment": "continuous polygon clipped to the inclusive UAV-P04 pixel-window rectangle",
            "inference_availability": "reference/oracle only; adjustment vectors are not assumed for a new orthomosaic",
            "chart_contract": CHART_CONTRACT,
        },
        "source_metadata": source_metadata,
        "material_problem_gate": gate,
        "buffer_selection": buffer_selection,
        "overall_geometry": next(
            row
            for row in summary_rows
            if row["group_type"] == "overall" and row["group_value"] == "all"
        ),
        "leakage_audit": leakage_audit,
        "artifact_validation": artifact_validation,
        "visual_evidence": {
            "local_only": True,
            "visual_comparison_filename": visual_comparison.name,
            "metric_figure_filename": metric_figure.name,
            "sample_ids": [row["sample_id"] for row in visual_rows],
        },
        "test_access": {
            "legacy_internal_test_manifest_rows_read": 0,
            "legacy_internal_test_annotation_objects_decoded": 0,
            "legacy_internal_test_pixel_reads": 0,
            "official_test_files_read": 0,
            "final_event_reads": 0,
        },
        "execution": {
            "duration_seconds": time.perf_counter() - start,
            "device": "cpu",
        },
        "limitations": [
            "The main audit contains 207 buildings from two orthomosaics and two events.",
            "Adjustment JSON files contain spatial vectors but no building IDs; direct availability is "
            "determined by a two-pixel polygon-distance tolerance.",
            "Polygon IoU is a deterministic 4x supersampled approximation; containment and area use "
            "continuous polygon geometry.",
            "The manually curated correction vectors are development references and are not "
            "automatically available for a new disaster orthomosaic.",
            "Classifier evidence is intentionally absent until the material-problem gate is reviewed.",
        ],
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(json_ready(summary), indent=2) + "\n", encoding="utf-8"
    )
    logger.info("GEOMETRY AUDIT COMPLETE", extra={"flush": True})
    logger.info(
        json.dumps(
            json_ready(
                {
                    "decision": decision,
                    "classifier_permitted": classifier_permitted,
                    "material_problem_gate": gate,
                    "buffer_selection": buffer_selection,
                }
            ),
            indent=2,
        ),
        extra={"flush": True},
    )


def main() -> None:
    args = parse_args()
    if args.data_root.name != p04.DATASET_NAME:
        raise ValueError(f"--data-root must be the {p04.DATASET_NAME} directory.")
    if args.scope != "train":
        raise ValueError(
            "The decision audit is preregistered for --scope train. Run all-source "
            "geometry only after the training decision is frozen."
        )
    start = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.local_output_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows = load_manifest(args.manifest)
    leakage_audit = validate_manifest_leakage(manifest_rows)
    adjustments_by_source, source_metadata = load_and_validate_adjustments(
        args.data_root
    )
    samples = load_samples(manifest_rows, args.data_root, args.scope)
    image_paths = {
        orthomosaic: imagery_path(args.data_root, orthomosaic)
        for orthomosaic in {sample.orthomosaic for sample in samples}
    }
    missing_images = [str(path) for path in image_paths.values() if not path.is_file()]
    if missing_images:
        raise FileNotFoundError(
            "Missing approved local imagery files: " + ", ".join(missing_images)
        )
    dimensions: dict[str, tuple[int, int]] = {}
    for orthomosaic, path in image_paths.items():
        with rasterio.open(path) as source:
            dimensions[orthomosaic] = (source.width, source.height)

    metric_rows: list[dict[str, Any]] = []
    corrected_by_id: dict[str, tuple[tuple[float, float], ...]] = {}
    for index, sample in enumerate(samples, start=1):
        width, height = dimensions[sample.orthomosaic]
        row, corrected = analyze_sample(
            sample,
            adjustments_by_source[sample.orthomosaic],
            width,
            height,
        )
        metric_rows.append(row)
        corrected_by_id[sample.sample_id] = corrected
        if index % 50 == 0 or index == len(samples):
            logger.info(f"geometry audit: {index}/{len(samples)}", extra={"flush": True})

    summary_rows = aggregate_geometry(metric_rows)
    gate = material_problem_gate(metric_rows)
    buffer_selection = select_practical_buffer(metric_rows)
    if not gate["material_problem"]:
        decision = "REJECT"
        audit_conclusion = "ALIGNMENT LOSS IS TOO SMALL TO JUSTIFY CLASSIFIER TRAINING"
        classifier_permitted = False
    else:
        decision = "PENDING"
        audit_conclusion = "MATERIAL ALIGNMENT LOSS EXISTS; CLASSIFIER GATE PASSED"
        classifier_permitted = True

    visual_rows = select_visual_samples(metric_rows)
    samples_by_id = {sample.sample_id: sample for sample in samples}
    visual_comparison = args.local_output_dir / "UAV-P05_geometry_visual-comparison.png"
    metric_figure = args.local_output_dir / "UAV-P05_geometry_metric-summary.png"
    create_visual_comparison(
        visual_comparison,
        visual_rows,
        samples_by_id,
        corrected_by_id,
        image_paths,
    )
    create_metric_figure(metric_figure, metric_rows)

    artifact_validation = validate_artifacts(
        metric_rows, summary_rows, source_metadata, visual_rows
    )
    write_csv(args.output_dir / "geometry_metrics.csv", metric_rows)
    write_csv(args.output_dir / "geometry_summary.csv", summary_rows)
    write_csv(
        args.output_dir / "visual_samples.csv",
        [
            {
                "sample_id": row["sample_id"],
                "event": row["event"],
                "orthomosaic": row["orthomosaic"],
                "label": row["label"],
                "selection_reason": row["selection_reason"],
                "corrected_outside_0pct_fraction": row[
                    "corrected_outside_0pct_fraction"
                ],
                "corrected_containment_5pct": row["corrected_containment_5pct"],
                "corrected_containment_10pct": row["corrected_containment_10pct"],
            }
            for row in visual_rows
        ],
    )
    (args.output_dir / "alignment_sources.json").write_text(
        json.dumps(json_ready(source_metadata), indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "leakage_audit.json").write_text(
        json.dumps(json_ready(leakage_audit), indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "artifact_validation.json").write_text(
        json.dumps(json_ready(artifact_validation), indent=2) + "\n",
        encoding="utf-8",
    )
    _write_summary(
        decision=decision,
        audit_conclusion=audit_conclusion,
        classifier_permitted=classifier_permitted,
        metric_rows=metric_rows,
        source_metadata=source_metadata,
        gate=gate,
        buffer_selection=buffer_selection,
        summary_rows=summary_rows,
        leakage_audit=leakage_audit,
        artifact_validation=artifact_validation,
        visual_comparison=visual_comparison,
        metric_figure=metric_figure,
        visual_rows=visual_rows,
        start=start,
        args=args,
    )


if __name__ == "__main__":
    main()
