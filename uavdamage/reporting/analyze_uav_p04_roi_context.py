#!/usr/bin/env python3

"""Run the descriptive UAV-P04 ROI and context-margin exploration.

The script reads only the two approved local UAV GeoTIFF/annotation pairs and
the historical manifest. It analyzes the nested 10%, 20%, and 30% TRAIN
subsets. Validation and internal-test pixels are never read.

Outputs are aggregate CSV/JSON reports and two compact evidence figures. The
script never writes crops, source imagery, annotations, or model-ready data.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from PIL import Image, ImageDraw
from rasterio.enums import Resampling
from rasterio.windows import Window

from uavdamage._logging import get_logger

logger = get_logger(__name__)


DATASET_NAME = "crasar_uas_preprocessing_dev_v1"
ALLOWED_ORTHOMOSAICS = {
    "1001-San-Carlos-Island.geo.tif": "Hurricane Ian",
    "20210901-Cocodrie-1.geo.tif": "Hurricane Ida",
}
ALLOWED_LABELS = (
    "no damage",
    "minor damage",
    "major damage",
    "destroyed",
)
SUBSET_FLAGS = {
    "train_10pct": "in_train_10pct",
    "train_20pct": "in_train_20pct",
    "train_30pct": "in_train_30pct",
}
EXPECTED_SUBSET_COUNTS = {
    "train_10pct": 69,
    "train_20pct": 138,
    "train_30pct": 207,
}
VARIANTS = (
    ("bounding_box", "Bounding box", 0.00, False),
    ("masked_building", "Masked building", 0.00, True),
    ("context_10pct", "+10% context", 0.10, False),
    ("context_25pct", "+25% context", 0.25, False),
    ("context_50pct", "+50% context", 0.50, False),
)
EXPLORATORY_CANDIDATE = "context_10pct"
DECISION = "NEEDS FULL DATA"
ALPHA_STRIPE_HEIGHT = 1024
VISUAL_TILE_SIZE = 224


@dataclass(frozen=True)
class Bounds:
    """Inclusive integer pixel bounds."""

    min_x: int
    min_y: int
    max_x: int
    max_y: int

    @property
    def width(self) -> int:
        return self.max_x - self.min_x + 1

    @property
    def height(self) -> int:
        return self.max_y - self.min_y + 1

    @property
    def area(self) -> int:
        return self.width * self.height

    def as_window(self) -> Window:
        return Window(self.min_x, self.min_y, self.width, self.height)


@dataclass(frozen=True)
class Sample:
    sample_id: str
    event: str
    orthomosaic: str
    record_index: int
    building_id: str
    label: str
    points: tuple[tuple[int, int], ...]
    base_bounds: Bounds
    subset_names: tuple[str, ...]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze UAV-P04 building isolation and context margins on the "
            "historical nested TRAIN subsets."
        )
    )
    parser.add_argument(
        "--data-root", required=True, type=Path, help=f"Local path to {DATASET_NAME}.",
    )
    parser.add_argument(
        "--manifest",
        required=True,
        type=Path,
        help="Path to the historical formal_manifest.csv.",
    )
    parser.add_argument(
        "--report-dir",
        required=True,
        type=Path,
        help="Directory for small aggregate CSV/JSON reports.",
    )
    parser.add_argument(
        "--assets-dir",
        required=True,
        type=Path,
        help="Directory for compact visual-evidence figures.",
    )
    return parser.parse_args()


def parse_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized not in {"true", "false"}:
        raise ValueError(f"Expected True or False, got {value!r}")
    return normalized == "true"


def resolve_source_path(data_root: Path, manifest_path: str) -> Path:
    parts = Path(manifest_path).parts
    if DATASET_NAME not in parts:
        raise ValueError(
            f"Manifest source path does not contain {DATASET_NAME}: " f"{manifest_path}"
        )
    dataset_index = parts.index(DATASET_NAME)
    return data_root.joinpath(*parts[dataset_index + 1 :])


def load_manifest_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def validate_manifest_subsets(rows: Sequence[dict[str, str]],) -> dict[str, set[str]]:
    subset_ids: dict[str, set[str]] = {}
    for subset_name, flag in SUBSET_FLAGS.items():
        ids = {
            row["id"]
            for row in rows
            if row["split"] == "train" and parse_bool(row[flag])
        }
        expected = EXPECTED_SUBSET_COUNTS[subset_name]
        if len(ids) != expected:
            raise ValueError(
                f"{subset_name} contains {len(ids)} unique TRAIN IDs; "
                f"expected {expected}."
            )
        subset_ids[subset_name] = ids

    if not subset_ids["train_10pct"] <= subset_ids["train_20pct"]:
        raise ValueError("The historical 10% subset is not nested in 20%.")
    if not subset_ids["train_20pct"] <= subset_ids["train_30pct"]:
        raise ValueError("The historical 20% subset is not nested in 30%.")

    selected_ids = subset_ids["train_30pct"]
    selected_rows = [row for row in rows if row["id"] in selected_ids]
    if any(row["split"] != "train" for row in selected_rows):
        raise ValueError("A selected subset ID appears outside TRAIN.")

    return subset_ids


def load_approved_annotations(
    rows: Sequence[dict[str, str]], data_root: Path
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Path]]:
    annotation_paths: dict[str, Path] = {}
    for row in rows:
        orthomosaic = row["orthomosaic"]
        if orthomosaic not in ALLOWED_ORTHOMOSAICS:
            raise ValueError(f"Unapproved orthomosaic in manifest: {orthomosaic}")
        if row["event"] != ALLOWED_ORTHOMOSAICS[orthomosaic]:
            raise ValueError(f"Event mismatch for {orthomosaic}: {row['event']}")
        path = resolve_source_path(data_root, row["annotation_path"])
        existing = annotation_paths.setdefault(orthomosaic, path)
        if existing != path:
            raise ValueError(f"Multiple annotation paths for {orthomosaic}")

    if set(annotation_paths) != set(ALLOWED_ORTHOMOSAICS):
        raise ValueError(
            "The manifest does not contain exactly the two approved pairs."
        )

    annotations: dict[str, list[dict[str, Any]]] = {}
    for orthomosaic, path in sorted(annotation_paths.items()):
        if not path.is_file():
            raise FileNotFoundError(path)
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(loaded, list):
            raise ValueError(f"Expected a list in {path}")
        annotations[orthomosaic] = loaded
    return annotations, annotation_paths


def source_image_paths(
    rows: Sequence[dict[str, str]], data_root: Path
) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for row in rows:
        orthomosaic = row["orthomosaic"]
        if orthomosaic not in ALLOWED_ORTHOMOSAICS:
            raise ValueError(f"Unapproved orthomosaic in manifest: {orthomosaic}")
        path = resolve_source_path(data_root, row["imagery_path"])
        existing = paths.setdefault(orthomosaic, path)
        if existing != path:
            raise ValueError(f"Multiple imagery paths for {orthomosaic}")
    if set(paths) != set(ALLOWED_ORTHOMOSAICS):
        raise ValueError("Expected exactly the two approved UAV GeoTIFF files.")
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    return paths


def points_from_record(record: dict[str, Any]) -> tuple[tuple[int, int], ...]:
    raw_points = record.get("pixels")
    if not isinstance(raw_points, list) or len(raw_points) < 3:
        raise ValueError("Annotation has fewer than three polygon points.")
    points = tuple(
        (int(round(float(point["x"]))), int(round(float(point["y"]))))
        for point in raw_points
    )
    return points


def build_samples(
    rows: Sequence[dict[str, str]],
    annotations: dict[str, list[dict[str, Any]]],
    subset_ids: dict[str, set[str]],
) -> list[Sample]:
    selected_ids = subset_ids["train_30pct"]
    selected_rows = [row for row in rows if row["id"] in selected_ids]
    if len(selected_rows) != EXPECTED_SUBSET_COUNTS["train_30pct"]:
        raise ValueError("The selected 30% rows are not unique in the manifest.")

    samples: list[Sample] = []
    for row in selected_rows:
        orthomosaic = row["orthomosaic"]
        record_index = int(row["record_index"])
        try:
            record = annotations[orthomosaic][record_index]
        except IndexError as exc:
            raise ValueError(
                f"Record {record_index} is absent from {orthomosaic}."
            ) from exc

        for field in ("id", "building_id", "label"):
            if str(record.get(field, "")) != row[field]:
                raise ValueError(
                    f"Manifest/annotation mismatch for {row['id']} field {field}."
                )
        if row["label"] not in ALLOWED_LABELS:
            raise ValueError(f"Unexpected selected label: {row['label']}")

        subset_names = tuple(
            subset_name for subset_name, ids in subset_ids.items() if row["id"] in ids
        )
        samples.append(
            Sample(
                sample_id=row["id"],
                event=row["event"],
                orthomosaic=orthomosaic,
                record_index=record_index,
                building_id=row["building_id"],
                label=row["label"],
                points=points_from_record(record),
                base_bounds=Bounds(
                    min_x=int(row["polygon_min_x"]),
                    min_y=int(row["polygon_min_y"]),
                    max_x=int(row["polygon_max_x"]),
                    max_y=int(row["polygon_max_y"]),
                ),
                subset_names=subset_names,
            )
        )
    return sorted(samples, key=lambda sample: sample.sample_id)


def expand_bounds(
    bounds: Bounds, margin_fraction: float, image_width: int, image_height: int,
) -> Bounds:
    if margin_fraction < 0:
        raise ValueError("margin_fraction cannot be negative")
    margin_x = int(math.ceil(bounds.width * margin_fraction))
    margin_y = int(math.ceil(bounds.height * margin_fraction))
    return Bounds(
        min_x=max(0, bounds.min_x - margin_x),
        min_y=max(0, bounds.min_y - margin_y),
        max_x=min(image_width - 1, bounds.max_x + margin_x),
        max_y=min(image_height - 1, bounds.max_y + margin_y),
    )


def polygon_mask(points: Sequence[tuple[int, int]], bounds: Bounds) -> np.ndarray:
    relative = [(x - bounds.min_x, y - bounds.min_y) for x, y in points]
    mask_image = Image.new("L", (bounds.width, bounds.height), 0)
    ImageDraw.Draw(mask_image).polygon(relative, fill=1)
    mask = np.asarray(mask_image, dtype=bool)
    if not mask.any():
        raise ValueError("Polygon rasterization produced an empty building mask.")
    return mask


def alpha_band_index(source: rasterio.io.DatasetReader) -> int:
    for index, interpretation in enumerate(source.colorinterp, start=1):
        if interpretation.name.lower() == "alpha":
            return index
    if source.count >= 4:
        return 4
    raise ValueError(f"{source.name} has no readable alpha band.")


def count_invalid_alpha(
    source: rasterio.io.DatasetReader,
    alpha_band: int,
    bounds_by_name: dict[str, Bounds],
) -> dict[str, int]:
    """Count alpha-zero pixels in nested bounds without a large full read."""
    outer = bounds_by_name["context_50pct"]
    counts = {name: 0 for name in bounds_by_name}

    for top in range(outer.min_y, outer.max_y + 1, ALPHA_STRIPE_HEIGHT):
        stripe_height = min(ALPHA_STRIPE_HEIGHT, outer.max_y - top + 1)
        alpha = source.read(
            alpha_band, window=Window(outer.min_x, top, outer.width, stripe_height),
        )
        for name, bounds in bounds_by_name.items():
            intersect_min_y = max(top, bounds.min_y)
            intersect_max_y = min(top + stripe_height - 1, bounds.max_y)
            if intersect_min_y > intersect_max_y:
                continue
            row_start = intersect_min_y - top
            row_stop = intersect_max_y - top + 1
            col_start = bounds.min_x - outer.min_x
            col_stop = bounds.max_x - outer.min_x + 1
            counts[name] += int(
                np.count_nonzero(alpha[row_start:row_stop, col_start:col_stop] == 0)
            )
    return counts


def analyze_sample(
    sample: Sample, source: rasterio.io.DatasetReader
) -> list[dict[str, Any]]:
    alpha_band = alpha_band_index(source)
    if source.count < 4:
        raise ValueError(f"{sample.orthomosaic} does not contain RGB plus alpha.")

    bounds_by_name: dict[str, Bounds] = {}
    masked_by_name: dict[str, bool] = {}
    requested_margins: dict[str, float] = {}
    for name, _, margin, masked in VARIANTS:
        bounds_by_name[name] = expand_bounds(
            sample.base_bounds, margin, source.width, source.height,
        )
        masked_by_name[name] = masked
        requested_margins[name] = margin

    invalid_by_name = count_invalid_alpha(source, alpha_band, bounds_by_name)
    building_mask = polygon_mask(sample.points, sample.base_bounds)
    base_alpha = source.read(alpha_band, window=sample.base_bounds.as_window())
    polygon_pixels = int(building_mask.sum())
    polygon_invalid_pixels = int(
        np.count_nonzero(np.logical_and(building_mask, base_alpha == 0))
    )
    valid_building_pixels = polygon_pixels - polygon_invalid_pixels
    base_square_side = max(sample.base_bounds.width, sample.base_bounds.height)

    rows: list[dict[str, Any]] = []
    for name, _, _, _ in VARIANTS:
        bounds = bounds_by_name[name]
        source_area = bounds.area
        square_side = max(bounds.width, bounds.height)
        canvas_area = square_side * square_side
        padding_pixels = canvas_area - source_area
        context_pixels = source_area - polygon_pixels
        invalid_source_pixels = invalid_by_name[name]
        context_invalid_pixels = max(0, invalid_source_pixels - polygon_invalid_pixels)
        retained_context_valid_pixels = (
            0 if masked_by_name[name] else context_pixels - context_invalid_pixels
        )
        visible_invalid_pixels = (
            polygon_invalid_pixels if masked_by_name[name] else invalid_source_pixels
        )
        visible_valid_pixels = valid_building_pixels + retained_context_valid_pixels
        requested_margin_x = int(
            math.ceil(sample.base_bounds.width * requested_margins[name])
        )
        requested_margin_y = int(
            math.ceil(sample.base_bounds.height * requested_margins[name])
        )
        clipped = (
            sample.base_bounds.min_x - requested_margin_x < 0
            or sample.base_bounds.min_y - requested_margin_y < 0
            or sample.base_bounds.max_x + requested_margin_x >= source.width
            or sample.base_bounds.max_y + requested_margin_y >= source.height
        )

        rows.append(
            {
                "sample_id": sample.sample_id,
                "event": sample.event,
                "orthomosaic": sample.orthomosaic,
                "label": sample.label,
                "subset_names": list(sample.subset_names),
                "variant": name,
                "margin_fraction_per_side": requested_margins[name],
                "masked_outside_polygon": masked_by_name[name],
                "crop_width": bounds.width,
                "crop_height": bounds.height,
                "square_side": square_side,
                "polygon_pixels": polygon_pixels,
                "valid_building_pixels": valid_building_pixels,
                "retained_context_valid_pixels": retained_context_valid_pixels,
                "invalid_source_pixels": invalid_source_pixels,
                "visible_invalid_pixels": visible_invalid_pixels,
                "padding_pixels": padding_pixels,
                "building_valid_fraction_polygon": (
                    valid_building_pixels / polygon_pixels
                ),
                "building_fraction_canvas": polygon_pixels / canvas_area,
                "retained_context_fraction_canvas": (
                    retained_context_valid_pixels / canvas_area
                ),
                "building_share_visible_valid": (
                    valid_building_pixels / visible_valid_pixels
                    if visible_valid_pixels
                    else 0.0
                ),
                "source_alpha_invalid_fraction": (invalid_source_pixels / source_area),
                "visible_alpha_invalid_fraction_canvas": (
                    visible_invalid_pixels / canvas_area
                ),
                "padding_fraction_canvas": padding_pixels / canvas_area,
                "effective_building_area_vs_bbox": (
                    (base_square_side / square_side) ** 2
                ),
                "margin_clipped_by_raster": clipped,
            }
        )
    return rows


PRIMARY_METRICS = (
    "building_valid_fraction_polygon",
    "building_fraction_canvas",
    "retained_context_fraction_canvas",
    "building_share_visible_valid",
    "source_alpha_invalid_fraction",
    "visible_alpha_invalid_fraction_canvas",
    "padding_fraction_canvas",
    "effective_building_area_vs_bbox",
)


def percentile(values: Sequence[float], value: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=float), value))


def summarize_group(
    rows: Sequence[dict[str, Any]], group_fields: dict[str, str]
) -> dict[str, Any]:
    result: dict[str, Any] = dict(group_fields)
    result["sample_count"] = len(rows)
    result["building_alpha_invalid_count"] = sum(
        float(row["building_valid_fraction_polygon"]) < 1.0 for row in rows
    )
    result["building_alpha_invalid_fraction"] = result[
        "building_alpha_invalid_count"
    ] / len(rows)
    result["source_alpha_invalid_count"] = sum(
        int(row["invalid_source_pixels"]) > 0 for row in rows
    )
    result["source_alpha_invalid_sample_fraction"] = result[
        "source_alpha_invalid_count"
    ] / len(rows)
    result["source_alpha_invalid_gt_1pct_count"] = sum(
        float(row["source_alpha_invalid_fraction"]) > 0.01 for row in rows
    )
    result["source_alpha_invalid_gt_1pct_fraction"] = result[
        "source_alpha_invalid_gt_1pct_count"
    ] / len(rows)
    result["source_alpha_invalid_gt_10pct_count"] = sum(
        float(row["source_alpha_invalid_fraction"]) > 0.10 for row in rows
    )
    result["source_alpha_invalid_gt_10pct_fraction"] = result[
        "source_alpha_invalid_gt_10pct_count"
    ] / len(rows)
    result["margin_clipped_count"] = sum(
        bool(row["margin_clipped_by_raster"]) for row in rows
    )
    result["margin_clipped_fraction"] = result["margin_clipped_count"] / len(rows)
    for metric in PRIMARY_METRICS:
        values = [float(row[metric]) for row in rows]
        result[f"{metric}_mean"] = float(np.mean(values))
        result[f"{metric}_median"] = float(np.median(values))
        result[f"{metric}_p05"] = percentile(values, 5)
        result[f"{metric}_p95"] = percentile(values, 95)
        result[f"{metric}_min"] = float(np.min(values))
        result[f"{metric}_max"] = float(np.max(values))
    return result


def aggregate_metrics(
    sample_rows: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    subset_rows: list[dict[str, Any]] = []
    class_rows: list[dict[str, Any]] = []
    event_rows: list[dict[str, Any]] = []

    for subset_name in SUBSET_FLAGS:
        for variant, _, _, _ in VARIANTS:
            group = [
                row
                for row in sample_rows
                if subset_name in row["subset_names"] and row["variant"] == variant
            ]
            subset_rows.append(
                summarize_group(group, {"subset": subset_name, "variant": variant})
            )

    for label in ALLOWED_LABELS:
        for variant, _, _, _ in VARIANTS:
            group = [
                row
                for row in sample_rows
                if "train_30pct" in row["subset_names"]
                and row["label"] == label
                and row["variant"] == variant
            ]
            class_rows.append(
                summarize_group(
                    group,
                    {"subset": "train_30pct", "label": label, "variant": variant,},
                )
            )

    for event in sorted(set(ALLOWED_ORTHOMOSAICS.values())):
        for variant, _, _, _ in VARIANTS:
            group = [
                row
                for row in sample_rows
                if "train_30pct" in row["subset_names"]
                and row["event"] == event
                and row["variant"] == variant
            ]
            event_rows.append(
                summarize_group(
                    group,
                    {"subset": "train_30pct", "event": event, "variant": variant,},
                )
            )

    return subset_rows, class_rows, event_rows


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"No rows to write to {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def select_visual_samples(
    samples: Sequence[Sample], sample_rows: Sequence[dict[str, Any]]
) -> list[Sample]:
    metrics_by_id = {
        row["sample_id"]: row for row in sample_rows if row["variant"] == "bounding_box"
    }
    sample_by_id = {sample.sample_id: sample for sample in samples}
    selected: list[Sample] = []

    for event in sorted(set(ALLOWED_ORTHOMOSAICS.values())):
        for label in ALLOWED_LABELS:
            candidates = [
                sample
                for sample in samples
                if "train_10pct" in sample.subset_names
                and sample.event == event
                and sample.label == label
            ]
            if not candidates:
                raise ValueError(f"No 10% visual candidate for {event}/{label}")
            with_invalid = [
                sample
                for sample in candidates
                if metrics_by_id[sample.sample_id]["source_alpha_invalid_fraction"] > 0
            ]
            if with_invalid:
                chosen = max(
                    with_invalid,
                    key=lambda sample: (
                        metrics_by_id[sample.sample_id][
                            "source_alpha_invalid_fraction"
                        ],
                        sample.sample_id,
                    ),
                )
            else:
                ordered = sorted(
                    candidates,
                    key=lambda sample: (
                        metrics_by_id[sample.sample_id]["polygon_pixels"],
                        sample.sample_id,
                    ),
                )
                chosen = ordered[len(ordered) // 2]
            selected.append(sample_by_id[chosen.sample_id])
    return selected


def render_variant_tile(
    sample: Sample, source: rasterio.io.DatasetReader, variant_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    variant = next(item for item in VARIANTS if item[0] == variant_name)
    _, _, margin, masked = variant
    bounds = expand_bounds(sample.base_bounds, margin, source.width, source.height)
    side = max(bounds.width, bounds.height)
    output_width = max(1, int(round(VISUAL_TILE_SIZE * bounds.width / side)))
    output_height = max(1, int(round(VISUAL_TILE_SIZE * bounds.height / side)))
    rgb = source.read(
        [1, 2, 3],
        window=bounds.as_window(),
        out_shape=(3, output_height, output_width),
        resampling=Resampling.bilinear,
    ).transpose(1, 2, 0)
    alpha = source.read(
        alpha_band_index(source),
        window=bounds.as_window(),
        out_shape=(output_height, output_width),
        resampling=Resampling.nearest,
    )
    rgb = np.asarray(rgb, dtype=np.uint8)
    rgb[alpha == 0] = 0

    point_array = np.asarray(
        [
            (
                (x - bounds.min_x) * output_width / bounds.width,
                (y - bounds.min_y) * output_height / bounds.height,
            )
            for x, y in sample.points
        ],
        dtype=float,
    )
    if masked:
        local_mask_image = Image.new("L", (output_width, output_height), 0)
        ImageDraw.Draw(local_mask_image).polygon(
            [tuple(point) for point in point_array], fill=1
        )
        local_mask = np.asarray(local_mask_image, dtype=bool)
        rgb[~local_mask] = 0

    canvas = np.zeros((VISUAL_TILE_SIZE, VISUAL_TILE_SIZE, 3), dtype=np.uint8)
    offset_x = (VISUAL_TILE_SIZE - output_width) // 2
    offset_y = (VISUAL_TILE_SIZE - output_height) // 2
    canvas[
        offset_y : offset_y + output_height, offset_x : offset_x + output_width,
    ] = rgb
    point_array[:, 0] += offset_x
    point_array[:, 1] += offset_y
    return canvas, point_array


def create_visual_comparison(
    path: Path, selected: Sequence[Sample], image_paths: dict[str, Path],
) -> None:
    figure, axes = plt.subplots(
        len(selected),
        len(VARIANTS),
        figsize=(13.5, 2.65 * len(selected)),
        squeeze=False,
    )
    sources = {
        orthomosaic: rasterio.open(image_path)
        for orthomosaic, image_path in image_paths.items()
    }
    try:
        for row_index, sample in enumerate(selected):
            source = sources[sample.orthomosaic]
            for column_index, (variant_name, label, _, _) in enumerate(VARIANTS):
                axis = axes[row_index, column_index]
                tile, outline = render_variant_tile(sample, source, variant_name)
                axis.imshow(tile)
                closed = np.vstack([outline, outline[0]])
                axis.plot(closed[:, 0], closed[:, 1], color="#ffd54a", linewidth=0.9)
                axis.set_xticks([])
                axis.set_yticks([])
                if row_index == 0:
                    axis.set_title(label, fontsize=10)
                if column_index == 0:
                    short_event = sample.event.replace("Hurricane ", "")
                    axis.set_ylabel(
                        f"{short_event} · {sample.label}\n{sample.sample_id[:8]}",
                        fontsize=8,
                    )
        figure.suptitle(
            "UAV-P04: same TRAIN-10% buildings across ROI/context variants\n"
            "Yellow outline marks the annotated building; black includes alpha-invalid, masking, and square padding",
            fontsize=12,
            y=0.997,
        )
        figure.tight_layout(rect=(0, 0, 1, 0.985))
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=140, bbox_inches="tight")
    finally:
        plt.close(figure)
        for source in sources.values():
            source.close()


def find_summary_row(
    rows: Sequence[dict[str, Any]], subset: str, variant: str
) -> dict[str, Any]:
    return next(
        row for row in rows if row["subset"] == subset and row["variant"] == variant
    )


def create_metric_comparison(path: Path, subset_rows: Sequence[dict[str, Any]]) -> None:
    subset_names = list(SUBSET_FLAGS)
    variant_names = [variant for variant, _, _, _ in VARIANTS]
    variant_labels = ["BBox", "Masked", "+10%", "+25%", "+50%"]
    x = np.arange(len(variant_names))
    panels = (
        ("building_fraction_canvas_mean", "Building pixels in square canvas"),
        (
            "retained_context_fraction_canvas_mean",
            "Visible valid context in square canvas",
        ),
        ("source_alpha_invalid_fraction_mean", "Alpha-invalid pixels in source crop",),
        ("padding_fraction_canvas_mean", "Synthetic square padding"),
    )
    figure, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    bar_width = 0.23
    colors = ("#d6e4ee", "#75a4bd", "#1f5d7a")
    hatches = ("//", "xx", "")
    for axis, (metric, title) in zip(axes.flat, panels):
        panel_max = 0.0
        for subset_index, subset in enumerate(subset_names):
            values = [
                100 * float(find_summary_row(subset_rows, subset, variant)[metric])
                for variant in variant_names
            ]
            panel_max = max(panel_max, max(values))
            axis.bar(
                x + (subset_index - 1) * bar_width,
                values,
                width=bar_width,
                label=subset.replace("train_", "").replace("pct", "%"),
                color=colors[subset_index],
                edgecolor="#173847",
                linewidth=0.65,
                hatch=hatches[subset_index],
            )
        axis.set_title(title)
        axis.set_ylabel("Mean percentage")
        axis.set_xticks(x, variant_labels)
        axis.set_ylim(0, max(1.0, panel_max * 1.12))
        axis.grid(axis="y", alpha=0.22)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    figure.suptitle(
        "UAV-P04 composition metrics on nested historical TRAIN subsets",
        fontsize=14,
        y=0.97,
    )
    figure.text(
        0.5,
        0.925,
        "Means for n=69, 138, and 207 buildings; internal test excluded",
        ha="center",
        fontsize=10,
        color="#394b55",
    )
    figure.tight_layout(rect=(0, 0.07, 1, 0.87))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, bbox_inches="tight", pad_inches=0.25)
    plt.close(figure)


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value


def build_summary(
    samples: Sequence[Sample],
    subset_rows: Sequence[dict[str, Any]],
    class_rows: Sequence[dict[str, Any]],
    event_rows: Sequence[dict[str, Any]],
    selected_visuals: Sequence[Sample],
    source_paths: dict[str, Path],
    annotation_paths: dict[str, Path],
    manifest_path: Path,
) -> dict[str, Any]:
    return {
        "experiment_id": "UAV-P04",
        "analysis_type": "exploratory descriptive composition audit",
        "decision": DECISION,
        "exploratory_candidate": EXPLORATORY_CANDIDATE,
        "selection_boundary": (
            "Candidate is provisional; confirmation requires additional "
            "development orthomosaics and downstream validation metrics."
        ),
        "sources": {
            "dataset": DATASET_NAME,
            "manifest": str(manifest_path),
            "geotiffs": {
                key: str(value) for key, value in sorted(source_paths.items())
            },
            "annotations": {
                key: str(value) for key, value in sorted(annotation_paths.items())
            },
        },
        "data_access": {
            "unique_train_buildings_read": len(samples),
            "validation_pixel_reads": 0,
            "internal_test_pixel_reads": 0,
            "subsets": EXPECTED_SUBSET_COUNTS,
        },
        "method": {
            "margin_definition": (
                "Fraction of the exact bounding-box width/height added on "
                "each corresponding side, clipped to the raster."
            ),
            "aspect_ratio": "preserved",
            "square_padding": "symmetric black padding",
            "alpha_validity": "alpha > 0",
            "alpha_invalid_rgb_fill": [0, 0, 0],
            "masked_building_exterior": [0, 0, 0],
            "autocontrast": False,
            "median_filter": False,
            "model_training": False,
        },
        "variants": [
            {
                "id": name,
                "label": label,
                "margin_fraction_per_side": margin,
                "masked_outside_polygon": masked,
            }
            for name, label, margin, masked in VARIANTS
        ],
        "aggregate_by_subset": list(subset_rows),
        "aggregate_by_class_train_30pct": list(class_rows),
        "aggregate_by_event_train_30pct": list(event_rows),
        "visual_sample_ids": [sample.sample_id for sample in selected_visuals],
        "limitations": [
            "Only two local development orthomosaics were available.",
            "The historical manifest does not isolate orthomosaics by split.",
            "No classification model or downstream F1 comparison was run.",
            "The internal test split was not inspected or used for selection.",
            "Black masked exteriors are provisional and do not resolve UAV-P09.",
        ],
    }


def run(args: argparse.Namespace) -> None:
    data_root = args.data_root.resolve()
    manifest_path = args.manifest.resolve()
    if data_root.name != DATASET_NAME:
        raise ValueError(f"data-root must be the approved {DATASET_NAME} directory.")
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)

    rows = load_manifest_rows(manifest_path)
    subset_ids = validate_manifest_subsets(rows)
    annotations, annotation_paths = load_approved_annotations(rows, data_root)
    image_paths = source_image_paths(rows, data_root)
    samples = build_samples(rows, annotations, subset_ids)

    samples_by_orthomosaic: dict[str, list[Sample]] = defaultdict(list)
    for sample in samples:
        samples_by_orthomosaic[sample.orthomosaic].append(sample)

    sample_metrics: list[dict[str, Any]] = []
    for orthomosaic, image_path in sorted(image_paths.items()):
        with rasterio.open(image_path) as source:
            if source.dtypes[0] != "uint8":
                raise ValueError(
                    f"{orthomosaic} is not uint8; intensity normalization is forbidden here."
                )
            for sample in samples_by_orthomosaic[orthomosaic]:
                sample_metrics.extend(analyze_sample(sample, source))

    subset_rows, class_rows, event_rows = aggregate_metrics(sample_metrics)
    selected_visuals = select_visual_samples(samples, sample_metrics)

    args.report_dir.mkdir(parents=True, exist_ok=True)
    args.assets_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.report_dir / "variant_metrics.csv", subset_rows)
    write_csv(args.report_dir / "class_metrics_30pct.csv", class_rows)
    write_csv(args.report_dir / "event_metrics_30pct.csv", event_rows)
    write_csv(
        args.report_dir / "visual_samples.csv",
        [
            {
                "sample_id": sample.sample_id,
                "event": sample.event,
                "orthomosaic": sample.orthomosaic,
                "record_index": sample.record_index,
                "label": sample.label,
                "selection_pool": "train_10pct",
            }
            for sample in selected_visuals
        ],
    )
    create_visual_comparison(
        args.assets_dir / "UAV-P04_visual-comparison.png",
        selected_visuals,
        image_paths,
    )
    create_metric_comparison(
        args.assets_dir / "UAV-P04_metric-comparison.png", subset_rows,
    )
    summary = build_summary(
        samples,
        subset_rows,
        class_rows,
        event_rows,
        selected_visuals,
        image_paths,
        annotation_paths,
        manifest_path,
    )
    (args.report_dir / "summary.json").write_text(
        json.dumps(json_ready(summary), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    logger.info(
        json.dumps(
            {
                "status": "complete",
                "decision": DECISION,
                "exploratory_candidate": EXPLORATORY_CANDIDATE,
                "train_samples_read": len(samples),
                "validation_pixel_reads": 0,
                "internal_test_pixel_reads": 0,
                "report_dir": str(args.report_dir),
                "assets_dir": str(args.assets_dir),
            },
            indent=2,
        )
    )


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
