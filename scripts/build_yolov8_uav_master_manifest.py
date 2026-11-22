#!/usr/bin/env python3
"""Build the phase-4 YOLOv8 UAV master manifest.

The manifest contains one row per source annotation. It applies the approved
four-class label boundary and UAV-P01 alpha rule, records original polygon and
crop geometry, computes deterministic crop signatures, and prepares exact and
visually reviewed perceptual-duplicate groups. It never assigns train or
validation roles; that belongs to phase 5.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import rasterio
from PIL import Image, ImageDraw
from rasterio.enums import Resampling
from rasterio.windows import Window

try:
    from scripts.uav_alpha_validity import should_reject_crop
    from scripts.validate_yolov8_uav_final_event_seal import (
        SealRules,
        audit_manifest,
        load_seal,
        prohibited_references,
    )
except ImportError:  # Support ``python scripts/...py``.
    from uav_alpha_validity import should_reject_crop
    from validate_yolov8_uav_final_event_seal import (
        SealRules,
        audit_manifest,
        load_seal,
        prohibited_references,
    )


DEFAULT_CONFIG = Path("configs/yolov8_uav_master_manifest.json")
DEFAULT_OUTPUT_DIR = Path(
    "outputs/local_context/yolov8_uav_phase4_master_manifest"
)
PIL_LANCZOS = (
    Image.Resampling.LANCZOS
    if hasattr(Image, "Resampling")
    else Image.LANCZOS
)
PIL_NEAREST = (
    Image.Resampling.NEAREST
    if hasattr(Image, "Resampling")
    else Image.NEAREST
)
ELIGIBILITY_STATES = {"ELIGIBLE", "EXCLUDED", "PENDING"}
REVIEW_DECISIONS = {"confirmed_duplicate", "not_duplicate"}


MANIFEST_FIELDS = (
    "sample_id",
    "sample_id_scheme",
    "annotation_id",
    "building_id",
    "building_group_id",
    "view_id",
    "record_index",
    "source",
    "source_file",
    "annotation_file",
    "annotation_filename",
    "publisher_partition",
    "project_development_override",
    "catalog_revision",
    "event",
    "label",
    "class_id",
    "polygon_point_count",
    "polygon_json",
    "boundary_json",
    "polygon_raw_min_x",
    "polygon_raw_min_y",
    "polygon_raw_max_x",
    "polygon_raw_max_y",
    "crop_min_x",
    "crop_min_y",
    "crop_max_x",
    "crop_max_y",
    "crop_width",
    "crop_height",
    "crop_geometry_json",
    "crop_clipped_to_raster",
    "raster_width",
    "raster_height",
    "alpha_valid_definition",
    "alpha_invalid_rgb_fill",
    "alpha_target_ignore_value",
    "polygon_pixel_count_in_raster",
    "polygon_alpha_invalid_pixel_count",
    "polygon_alpha_invalid_fraction",
    "polygon_alpha_valid_fraction",
    "alpha_rejection_operator",
    "alpha_rejection_threshold",
    "exact_hash_sha256",
    "phash64",
    "exact_duplicate_group",
    "perceptual_duplicate_group",
    "duplicate_review_status",
    "orthomosaic_group",
    "flight_group",
    "sequence_group",
    "eligibility_status",
    "eligible",
    "exclusion_reason",
    "pending_reason",
    "future_split",
    "augmentation_applied",
    "dark_rgb_validity_used",
    "global_auto_contrast_applied",
    "median_3x3_applied",
)


@dataclass(frozen=True)
class Bounds:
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

    def window(self) -> Window:
        return Window(self.min_x, self.min_y, self.width, self.height)


class UnionFind:
    def __init__(self, values: Iterable[str]) -> None:
        self.parent = {value: value for value in values}

    def find(self, value: str) -> str:
        parent = self.parent[value]
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union(self, left: str, right: str) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        if left_root < right_root:
            self.parent[right_root] = left_root
        else:
            self.parent[left_root] = right_root


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--review-csv",
        type=Path,
        help=(
            "Optional manual pHash review with sample_id_1, sample_id_2, "
            "decision, and optional note columns."
        ),
    )
    parser.add_argument(
        "--allow-missing-imagery",
        action="store_true",
        help=(
            "Write annotation rows as PENDING when an approved GeoTIFF is "
            "missing. The resulting manifest cannot complete phase 4."
        ),
    )
    parser.add_argument(
        "--verify-source-hashes",
        action="store_true",
        help="Verify full SHA-256 digests in addition to required byte sizes.",
    )
    parser.add_argument(
        "--write-candidate-sheets",
        action="store_true",
        help="Write local side-by-side images for pHash visual review.",
    )
    return parser.parse_args()


def compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_digest(namespace: str, *values: Any) -> str:
    payload = compact_json([namespace, *values])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def stable_sample_id(
    namespace: str,
    event: str,
    source_file: str,
    annotation_id: str,
) -> str:
    return stable_digest(namespace, event, source_file, annotation_id)


def stable_building_group(namespace: str, building_id: str) -> str:
    return f"building::{stable_digest(namespace, building_id)[:20]}"


def append_reason(row: dict[str, Any], field: str, reason: str) -> None:
    current = [item for item in str(row.get(field, "")).split(";") if item]
    if reason not in current:
        current.append(reason)
    row[field] = ";".join(current)


def set_excluded(row: dict[str, Any], reason: str) -> None:
    row["eligibility_status"] = "EXCLUDED"
    row["eligible"] = False
    append_reason(row, "exclusion_reason", reason)
    row["pending_reason"] = ""


def set_pending(row: dict[str, Any], reason: str) -> None:
    if row.get("eligibility_status") == "EXCLUDED":
        return
    row["eligibility_status"] = "PENDING"
    row["eligible"] = False
    append_reason(row, "pending_reason", reason)


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as source:
        config = json.load(source)
    if not isinstance(config, dict):
        raise ValueError("Master-manifest configuration must be a JSON object.")
    return config


def validate_config(config: dict[str, Any], rules: SealRules) -> None:
    if config.get("manifest_id") != "Y8-UAV-MASTER-MANIFEST-v1":
        raise ValueError("Unexpected master-manifest ID.")
    if config.get("protocol_id") != "Y8-UAV-PROTOCOL-v1":
        raise ValueError("Unexpected YOLO UAV protocol ID.")
    labels = config.get("eligible_labels")
    if labels != {
        "no damage": 0,
        "minor damage": 1,
        "major damage": 2,
        "destroyed": 3,
    }:
        raise ValueError("The four-class mapping differs from the fixed protocol.")
    alpha = config.get("alpha_policy", {})
    if alpha.get("valid_when") != "alpha > 0":
        raise ValueError("Alpha validity must be defined as alpha > 0.")
    if alpha.get("invalid_rgb_fill") != [0, 0, 0]:
        raise ValueError("Alpha-invalid RGB must use black fill.")
    if alpha.get("target_ignore_value") != 255:
        raise ValueError("Alpha-invalid targets must retain IGNORE=255 semantics.")
    if alpha.get("rejection_operator") != ">" or alpha.get(
        "rejection_threshold"
    ) != 0.5:
        raise ValueError("Alpha rejection must be strictly greater than 0.50.")
    crop = config.get("crop_policy", {})
    if crop.get("margin_fraction") != 0.0 or crop.get("render_size") != 96:
        raise ValueError("Phase-4 crop signatures must use the fixed 0%/96px baseline.")
    prohibited = set(config.get("prohibited_processing", []))
    required_prohibitions = {
        "dark_rgb_missing_data_heuristic",
        "global_auto_contrast",
        "median_3x3_denoising",
        "augmentation",
    }
    if not required_prohibitions.issubset(prohibited):
        raise ValueError("A rejected or phase-forbidden transformation is not blocked.")
    sources = config.get("sources")
    if not isinstance(sources, list) or len(sources) != 5:
        raise ValueError("Exactly five approved development sources are required.")
    names = [str(source.get("orthomosaic", "")) for source in sources]
    if len(names) != len(set(names)) or any(not name for name in names):
        raise ValueError("Approved source names must be non-empty and unique.")
    for source in sources:
        matches = prohibited_references(
            {"approved_source": compact_json(source)}, rules
        )
        if matches:
            raise ValueError(
                "Master-manifest configuration references sealed final-event data."
            )
        if (
            str(source.get("publisher_partition")) == "Test"
            and source.get("project_development_override") is not True
        ):
            raise ValueError(
                "Publisher-Test sources require an explicit development override."
            )


def load_records(path: Path) -> list[dict[str, Any]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"Expected a JSON array of objects: {path}")
    return rows


def polygon_points(record: dict[str, Any]) -> tuple[tuple[int, int], ...]:
    raw_points = record.get("pixels")
    if not isinstance(raw_points, list) or len(raw_points) < 3:
        raise ValueError("polygon_has_fewer_than_three_points")
    points: list[tuple[int, int]] = []
    for point in raw_points:
        if not isinstance(point, dict) or "x" not in point or "y" not in point:
            raise ValueError("polygon_point_missing_xy")
        points.append(
            (int(round(float(point["x"]))), int(round(float(point["y"]))))
        )
    if len(set(points)) < 3:
        raise ValueError("polygon_has_fewer_than_three_unique_points")
    return tuple(points)


def bounds_from_points(points: Sequence[tuple[int, int]]) -> Bounds:
    return Bounds(
        min(point[0] for point in points),
        min(point[1] for point in points),
        max(point[0] for point in points),
        max(point[1] for point in points),
    )


def clip_bounds(bounds: Bounds, width: int, height: int) -> Bounds | None:
    clipped = Bounds(
        max(0, bounds.min_x),
        max(0, bounds.min_y),
        min(width - 1, bounds.max_x),
        min(height - 1, bounds.max_y),
    )
    if clipped.width < 1 or clipped.height < 1:
        return None
    return clipped


def alpha_band_index(source: rasterio.io.DatasetReader) -> int:
    for index, interpretation in enumerate(source.colorinterp, start=1):
        if interpretation.name.casefold() == "alpha":
            return index
    if source.count >= 4:
        return 4
    raise ValueError(f"Approved source has no alpha band: {source.name}")


def local_polygon_points(
    points: Sequence[tuple[int, int]],
    bounds: Bounds,
    output_width: int,
    output_height: int,
) -> list[tuple[float, float]]:
    return [
        (
            (x - bounds.min_x) * output_width / bounds.width,
            (y - bounds.min_y) * output_height / bounds.height,
        )
        for x, y in points
    ]


def polygon_alpha_statistics(
    source: rasterio.io.DatasetReader,
    points: Sequence[tuple[int, int]],
    bounds: Bounds,
) -> dict[str, Any]:
    alpha = source.read(alpha_band_index(source), window=bounds.window())
    mask_image = Image.new("L", (bounds.width, bounds.height), 0)
    relative_points = [
        (x - bounds.min_x, y - bounds.min_y) for x, y in points
    ]
    ImageDraw.Draw(mask_image).polygon(relative_points, fill=1)
    polygon_mask = np.asarray(mask_image, dtype=bool)
    polygon_pixels = int(polygon_mask.sum())
    if polygon_pixels == 0:
        raise ValueError("polygon_rasterizes_to_zero_pixels")
    invalid_pixels = int(np.logical_and(polygon_mask, alpha == 0).sum())
    invalid_fraction = invalid_pixels / polygon_pixels
    return {
        "polygon_pixel_count_in_raster": polygon_pixels,
        "polygon_alpha_invalid_pixel_count": invalid_pixels,
        "polygon_alpha_invalid_fraction": invalid_fraction,
        "polygon_alpha_valid_fraction": 1.0 - invalid_fraction,
    }


def render_crop(
    source: rasterio.io.DatasetReader,
    bounds: Bounds,
    input_size: int,
) -> np.ndarray:
    side = max(bounds.width, bounds.height)
    output_width = max(1, int(round(input_size * bounds.width / side)))
    output_height = max(1, int(round(input_size * bounds.height / side)))
    rgb = source.read(
        [1, 2, 3],
        window=bounds.window(),
        out_shape=(3, output_height, output_width),
        resampling=Resampling.bilinear,
    ).transpose(1, 2, 0)
    alpha = source.read(
        alpha_band_index(source),
        window=bounds.window(),
        out_shape=(output_height, output_width),
        resampling=Resampling.nearest,
    )
    rgb = np.asarray(rgb, dtype=np.uint8)
    rgb[alpha == 0] = 0
    canvas = np.zeros((input_size, input_size, 3), dtype=np.uint8)
    offset_x = (input_size - output_width) // 2
    offset_y = (input_size - output_height) // 2
    canvas[
        offset_y : offset_y + output_height,
        offset_x : offset_x + output_width,
    ] = rgb
    return canvas


def dct_matrix(size: int) -> np.ndarray:
    matrix = np.empty((size, size), dtype=np.float64)
    factor = math.pi / (2 * size)
    for frequency in range(size):
        scale = math.sqrt(1 / size) if frequency == 0 else math.sqrt(2 / size)
        for position in range(size):
            matrix[frequency, position] = scale * math.cos(
                (2 * position + 1) * frequency * factor
            )
    return matrix


PHASH_DCT = dct_matrix(32)


def compute_phash(image: np.ndarray, hash_size: int = 8) -> str:
    gray = np.asarray(Image.fromarray(image).convert("L"), dtype=np.float64)
    if gray.shape != (32, 32):
        gray = np.asarray(
            Image.fromarray(gray.astype(np.uint8)).resize((32, 32), PIL_LANCZOS),
            dtype=np.float64,
        )
    transformed = PHASH_DCT @ gray @ PHASH_DCT.T
    low_frequency = transformed[:hash_size, :hash_size].flatten()
    median = np.median(low_frequency[1:])
    bits = low_frequency > median
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return f"{value:016x}"


def hamming_distance(left: str, right: str) -> int:
    return bin(int(left, 16) ^ int(right, 16)).count("1")


def base_manifest_row(
    config: dict[str, Any],
    source_spec: dict[str, Any],
    record: dict[str, Any],
    record_index: int,
) -> dict[str, Any]:
    annotation_id = str(record.get("id", "")).strip()
    building_id = str(record.get("building_id", "")).strip()
    event = str(source_spec["event"])
    source_file = str(source_spec["orthomosaic"])
    sample_id = stable_sample_id(
        str(config["sample_id_namespace"]),
        event,
        source_file,
        annotation_id or f"missing-id-record-{record_index}",
    )
    label = str(record.get("label", "")).strip()
    labels = config["eligible_labels"]
    row = {field: "" for field in MANIFEST_FIELDS}
    row.update(
        {
            "sample_id": sample_id,
            "sample_id_scheme": config["sample_id_namespace"],
            "annotation_id": annotation_id,
            "building_id": building_id,
            "building_group_id": (
                stable_building_group(
                    str(config["building_group_namespace"]), building_id
                )
                if building_id
                else f"building::missing::{sample_id[:20]}"
            ),
            "view_id": str(record.get("view_id", "")),
            "record_index": record_index,
            "source": str(record.get("source", "")),
            "source_file": source_file,
            "annotation_file": str(source_spec["annotation_path"]),
            "annotation_filename": str(record.get("filename", "")),
            "publisher_partition": source_spec["publisher_partition"],
            "project_development_override": bool(
                source_spec["project_development_override"]
            ),
            "catalog_revision": source_spec["catalog_revision"],
            "event": event,
            "label": label,
            "class_id": labels.get(label, ""),
            "boundary_json": compact_json(record.get("boundary")),
            "alpha_valid_definition": config["alpha_policy"]["valid_when"],
            "alpha_invalid_rgb_fill": compact_json(
                config["alpha_policy"]["invalid_rgb_fill"]
            ),
            "alpha_target_ignore_value": config["alpha_policy"][
                "target_ignore_value"
            ],
            "alpha_rejection_operator": config["alpha_policy"][
                "rejection_operator"
            ],
            "alpha_rejection_threshold": config["alpha_policy"][
                "rejection_threshold"
            ],
            "orthomosaic_group": f"orthomosaic::{source_file}",
            "flight_group": f"orthomosaic_surrogate::{source_file}",
            "sequence_group": f"orthomosaic_surrogate::{source_file}",
            "eligibility_status": "ELIGIBLE",
            "eligible": True,
            "future_split": "UNASSIGNED",
            "augmentation_applied": False,
            "dark_rgb_validity_used": False,
            "global_auto_contrast_applied": False,
            "median_3x3_applied": False,
        }
    )
    if label not in labels:
        set_excluded(row, f"label_excluded::{label or '<missing>'}")
    if not annotation_id:
        set_excluded(row, "annotation_id_missing")
    if not building_id:
        set_excluded(row, "building_id_missing")
    return row


def add_geometry(row: dict[str, Any], points: Sequence[tuple[int, int]]) -> Bounds:
    raw_bounds = bounds_from_points(points)
    row.update(
        {
            "polygon_point_count": len(points),
            "polygon_json": compact_json(points),
            "polygon_raw_min_x": raw_bounds.min_x,
            "polygon_raw_min_y": raw_bounds.min_y,
            "polygon_raw_max_x": raw_bounds.max_x,
            "polygon_raw_max_y": raw_bounds.max_y,
        }
    )
    return raw_bounds


def add_crop_geometry(row: dict[str, Any], bounds: Bounds) -> None:
    row.update(
        {
            "crop_min_x": bounds.min_x,
            "crop_min_y": bounds.min_y,
            "crop_max_x": bounds.max_x,
            "crop_max_y": bounds.max_y,
            "crop_width": bounds.width,
            "crop_height": bounds.height,
            "crop_geometry_json": compact_json(
                [
                    [bounds.min_x, bounds.min_y],
                    [bounds.max_x, bounds.min_y],
                    [bounds.max_x, bounds.max_y],
                    [bounds.min_x, bounds.max_y],
                ]
            ),
        }
    )


def verify_file(
    path: Path,
    expected_size: int,
    expected_sha256: str,
    verify_hash: bool,
) -> dict[str, Any]:
    actual_size = path.stat().st_size
    if actual_size != expected_size:
        raise ValueError(
            f"Unexpected size for {path}: {actual_size}; expected {expected_size}."
        )
    actual_hash = sha256_file(path) if verify_hash else None
    if verify_hash and actual_hash != expected_sha256:
        raise ValueError(f"Unexpected SHA-256 for approved source file: {path}")
    return {
        "relative_path": str(path),
        "size_bytes": actual_size,
        "expected_sha256": expected_sha256,
        "verified_sha256": actual_hash,
        "hash_verified": verify_hash,
    }


def process_source(
    config: dict[str, Any],
    source_spec: dict[str, Any],
    data_root: Path,
    allow_missing_imagery: bool,
    verify_hashes: bool,
) -> tuple[
    list[dict[str, Any]],
    dict[str, np.ndarray],
    dict[str, Any],
]:
    annotation_path = data_root / str(source_spec["annotation_path"])
    imagery_path = data_root / str(source_spec["imagery_path"])
    if not annotation_path.is_file():
        raise FileNotFoundError(f"Missing approved annotation: {annotation_path}")
    annotation_fingerprint = verify_file(
        annotation_path,
        int(source_spec["annotation_size_bytes"]),
        str(source_spec["annotation_sha256"]),
        verify_hashes,
    )
    records = load_records(annotation_path)
    if len(records) != int(source_spec["expected_raw_records"]):
        raise ValueError(
            f"{source_spec['orthomosaic']} has {len(records)} records; expected "
            f"{source_spec['expected_raw_records']}."
        )
    labels = config["eligible_labels"]
    four_class_count = sum(str(row.get("label", "")).strip() in labels for row in records)
    if four_class_count != int(source_spec["expected_four_class_records"]):
        raise ValueError(
            f"{source_spec['orthomosaic']} has {four_class_count} four-class "
            f"records; expected {source_spec['expected_four_class_records']}."
        )

    imagery_present = imagery_path.is_file()
    if not imagery_present and not allow_missing_imagery:
        raise FileNotFoundError(f"Missing approved imagery: {imagery_path}")
    imagery_fingerprint: dict[str, Any] = {
        "relative_path": str(imagery_path),
        "present": imagery_present,
        "size_bytes": None,
        "expected_sha256": source_spec["imagery_sha256"],
        "verified_sha256": None,
        "hash_verified": False,
    }
    if imagery_present:
        imagery_fingerprint.update(
            verify_file(
                imagery_path,
                int(source_spec["imagery_size_bytes"]),
                str(source_spec["imagery_sha256"]),
                verify_hashes,
            )
        )
        imagery_fingerprint["present"] = True

    rows: list[dict[str, Any]] = []
    images: dict[str, np.ndarray] = {}
    source_reader = rasterio.open(imagery_path) if imagery_present else None
    try:
        if source_reader is not None:
            alpha_band_index(source_reader)
        seen_annotation_ids: set[str] = set()
        for record_index, record in enumerate(records):
            row = base_manifest_row(config, source_spec, record, record_index)
            annotation_id = str(row["annotation_id"])
            if annotation_id and annotation_id in seen_annotation_ids:
                set_excluded(row, "duplicate_annotation_id_within_source")
            seen_annotation_ids.add(annotation_id)
            try:
                points = polygon_points(record)
                raw_bounds = add_geometry(row, points)
            except (TypeError, ValueError) as exc:
                set_excluded(row, str(exc))
                rows.append(row)
                continue

            if source_reader is None:
                add_crop_geometry(row, raw_bounds)
                row["crop_clipped_to_raster"] = ""
                if row["eligibility_status"] != "EXCLUDED":
                    set_pending(row, "source_imagery_missing")
                rows.append(row)
                continue

            row["raster_width"] = source_reader.width
            row["raster_height"] = source_reader.height
            clipped = clip_bounds(raw_bounds, source_reader.width, source_reader.height)
            if clipped is None:
                set_excluded(row, "polygon_outside_raster")
                rows.append(row)
                continue
            add_crop_geometry(row, clipped)
            row["crop_clipped_to_raster"] = clipped != raw_bounds
            try:
                alpha_stats = polygon_alpha_statistics(source_reader, points, clipped)
                row.update(alpha_stats)
                if should_reject_crop(
                    float(alpha_stats["polygon_alpha_invalid_fraction"]),
                    float(config["alpha_policy"]["rejection_threshold"]),
                ):
                    set_excluded(
                        row,
                        "polygon_alpha_invalid_fraction_gt_0p50",
                    )
                image = render_crop(
                    source_reader,
                    clipped,
                    int(config["crop_policy"]["render_size"]),
                )
                row["exact_hash_sha256"] = hashlib.sha256(image.tobytes()).hexdigest()
                row["phash64"] = compute_phash(image)
                images[str(row["sample_id"])] = image
            except (TypeError, ValueError) as exc:
                set_excluded(row, str(exc))
            rows.append(row)
            if (record_index + 1) % 100 == 0 or record_index + 1 == len(records):
                print(
                    f"{source_spec['orthomosaic']}: {record_index + 1}/{len(records)}",
                    flush=True,
                )
    finally:
        if source_reader is not None:
            source_reader.close()

    source_summary = {
        "orthomosaic": source_spec["orthomosaic"],
        "event": source_spec["event"],
        "publisher_partition": source_spec["publisher_partition"],
        "project_development_override": source_spec["project_development_override"],
        "raw_records": len(rows),
        "four_class_records": four_class_count,
        "imagery_present": imagery_present,
        "annotation": annotation_fingerprint,
        "imagery": imagery_fingerprint,
    }
    return rows, images, source_summary


def pair_key(left: str, right: str) -> tuple[str, str]:
    return tuple(sorted((left, right)))


def load_reviews(path: Path | None) -> dict[tuple[str, str], dict[str, str]]:
    if path is None:
        return {}
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        required = {"sample_id_1", "sample_id_2", "decision"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("pHash review CSV is missing required columns.")
        reviews: dict[tuple[str, str], dict[str, str]] = {}
        for row_number, row in enumerate(reader, start=2):
            left = str(row.get("sample_id_1", "")).strip()
            right = str(row.get("sample_id_2", "")).strip()
            decision = str(row.get("decision", "")).strip()
            if not left or not right or left == right:
                raise ValueError(f"Invalid pHash review pair on row {row_number}.")
            if decision not in REVIEW_DECISIONS:
                raise ValueError(
                    f"Invalid pHash review decision on row {row_number}: {decision}."
                )
            key = pair_key(left, right)
            if key in reviews:
                raise ValueError(f"Duplicate pHash review pair on row {row_number}.")
            reviews[key] = {
                "decision": decision,
                "note": str(row.get("note", "")),
            }
    return reviews


def exact_group_id(exact_hash: str, sample_id: str) -> str:
    if exact_hash:
        return f"exact::{exact_hash[:20]}"
    return f"exact_unavailable::{sample_id[:20]}"


def assign_duplicate_groups(
    rows: Sequence[dict[str, Any]],
    threshold: int,
    reviews: dict[tuple[str, str], dict[str, str]] | None = None,
) -> list[dict[str, Any]]:
    if threshold < 0:
        raise ValueError("pHash threshold must be non-negative.")
    sample_ids = [str(row["sample_id"]) for row in rows]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("Master manifest contains duplicate sample IDs.")
    union_find = UnionFind(sample_ids)
    rows_by_id = {str(row["sample_id"]): row for row in rows}
    exact_members: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        sample_id = str(row["sample_id"])
        exact_hash = str(row.get("exact_hash_sha256", ""))
        group = exact_group_id(exact_hash, sample_id)
        row["exact_duplicate_group"] = group
        exact_members[group].append(sample_id)
    for members in exact_members.values():
        for sample_id in members[1:]:
            union_find.union(members[0], sample_id)

    active_rows = [
        row
        for row in rows
        if row.get("eligibility_status") == "ELIGIBLE" and row.get("phash64")
    ]
    review_map = dict(reviews or {})
    used_reviews: set[tuple[str, str]] = set()
    candidate_pairs: list[dict[str, Any]] = []
    candidate_statuses: dict[str, set[str]] = defaultdict(set)
    phash_values = [int(str(row["phash64"]), 16) for row in active_rows]
    for left_index, left in enumerate(active_rows):
        left_id = str(left["sample_id"])
        for right_index in range(left_index + 1, len(active_rows)):
            right = active_rows[right_index]
            right_id = str(right["sample_id"])
            exact = bool(
                left["exact_hash_sha256"] == right["exact_hash_sha256"]
            )
            distance = bin(
                phash_values[left_index] ^ phash_values[right_index]
            ).count("1")
            if not exact and distance > threshold:
                continue
            key = pair_key(left_id, right_id)
            review = review_map.get(key)
            if review is not None:
                used_reviews.add(key)
            if exact:
                if review and review["decision"] == "not_duplicate":
                    raise ValueError(
                        "An exact pixel duplicate cannot be reviewed as not_duplicate."
                    )
                decision = "not_required_exact"
                confirmed = True
            else:
                decision = review["decision"] if review else "unreviewed"
                confirmed = decision == "confirmed_duplicate"
            if confirmed:
                union_find.union(left_id, right_id)
            status = (
                "EXACT_DUPLICATE"
                if exact
                else "PENDING_VISUAL_REVIEW"
                if decision == "unreviewed"
                else "CONFIRMED_PERCEPTUAL_DUPLICATE"
                if confirmed
                else "REVIEWED_NOT_DUPLICATE"
            )
            candidate_statuses[left_id].add(status)
            candidate_statuses[right_id].add(status)
            candidate_pairs.append(
                {
                    "sample_id_1": left_id,
                    "building_id_1": left["building_id"],
                    "event_1": left["event"],
                    "source_file_1": left["source_file"],
                    "label_1": left["label"],
                    "sample_id_2": right_id,
                    "building_id_2": right["building_id"],
                    "event_2": right["event"],
                    "source_file_2": right["source_file"],
                    "label_2": right["label"],
                    "exact_duplicate": exact,
                    "phash_distance": distance,
                    "cross_source": left["source_file"] != right["source_file"],
                    "cross_event": left["event"] != right["event"],
                    "decision": decision,
                    "confirmed_duplicate": confirmed,
                    "note": review["note"] if review else "",
                }
            )
    unused = sorted(set(review_map) - used_reviews)
    if unused:
        raise ValueError(
            "pHash review contains pairs that are not current candidates: "
            + ", ".join(f"{left}/{right}" for left, right in unused)
        )

    members_by_root: dict[str, list[str]] = defaultdict(list)
    for sample_id in sample_ids:
        members_by_root[union_find.find(sample_id)].append(sample_id)
    group_by_id: dict[str, str] = {}
    for members in members_by_root.values():
        group_id = f"phash::{stable_digest('phash-group-v1', *sorted(members))[:20]}"
        for sample_id in members:
            group_by_id[sample_id] = group_id
    for row in rows:
        sample_id = str(row["sample_id"])
        row["perceptual_duplicate_group"] = group_by_id[sample_id]
        statuses = candidate_statuses.get(sample_id, set())
        if "PENDING_VISUAL_REVIEW" in statuses:
            row["duplicate_review_status"] = "PENDING_VISUAL_REVIEW"
        elif "EXACT_DUPLICATE" in statuses:
            row["duplicate_review_status"] = "EXACT_DUPLICATE"
        elif "CONFIRMED_PERCEPTUAL_DUPLICATE" in statuses:
            row["duplicate_review_status"] = "CONFIRMED_PERCEPTUAL_DUPLICATE"
        elif "REVIEWED_NOT_DUPLICATE" in statuses:
            row["duplicate_review_status"] = "REVIEWED_NOT_DUPLICATE"
        elif row.get("phash64"):
            row["duplicate_review_status"] = "NO_CANDIDATE"
        else:
            row["duplicate_review_status"] = "NOT_AVAILABLE"
    return candidate_pairs


def apply_identity_conflict_gates(rows: Sequence[dict[str, Any]]) -> None:
    for field, reason in (
        ("building_group_id", "building_group_label_conflict"),
        ("exact_duplicate_group", "exact_duplicate_label_conflict"),
        ("perceptual_duplicate_group", "perceptual_duplicate_label_conflict"),
    ):
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            if row.get("eligibility_status") == "ELIGIBLE":
                grouped[str(row[field])].append(row)
        for members in grouped.values():
            if len({str(row["label"]) for row in members}) > 1:
                for row in members:
                    set_pending(row, reason)


def write_csv(
    path: Path,
    rows: Sequence[dict[str, Any]],
    fieldnames: Sequence[str] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        ordered: list[str] = []
        for row in rows:
            for field in row:
                if field not in ordered:
                    ordered.append(field)
        fieldnames = ordered
    with path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_review_template(
    path: Path, candidate_pairs: Sequence[dict[str, Any]]
) -> None:
    rows = [
        {
            "sample_id_1": row["sample_id_1"],
            "sample_id_2": row["sample_id_2"],
            "phash_distance": row["phash_distance"],
            "label_1": row["label_1"],
            "label_2": row["label_2"],
            "source_file_1": row["source_file_1"],
            "source_file_2": row["source_file_2"],
            "decision": "" if row["decision"] == "unreviewed" else row["decision"],
            "note": row["note"],
        }
        for row in candidate_pairs
        if not row["exact_duplicate"]
    ]
    write_csv(
        path,
        rows,
        (
            "sample_id_1",
            "sample_id_2",
            "phash_distance",
            "label_1",
            "label_2",
            "source_file_1",
            "source_file_2",
            "decision",
            "note",
        ),
    )


def write_candidate_sheets(
    output_dir: Path,
    candidate_pairs: Sequence[dict[str, Any]],
    images: dict[str, np.ndarray],
) -> int:
    sheet_dir = output_dir / "duplicate_review_candidates"
    sheet_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for index, pair in enumerate(candidate_pairs, start=1):
        if pair["exact_duplicate"]:
            continue
        left = images.get(str(pair["sample_id_1"]))
        right = images.get(str(pair["sample_id_2"]))
        if left is None or right is None:
            continue
        scale = 3
        tile_size = left.shape[0] * scale
        header_height = 80
        sheet = Image.new("RGB", (tile_size * 2, tile_size + header_height), "white")
        sheet.paste(
            Image.fromarray(left).resize((tile_size, tile_size), PIL_NEAREST),
            (0, header_height),
        )
        sheet.paste(
            Image.fromarray(right).resize((tile_size, tile_size), PIL_NEAREST),
            (tile_size, header_height),
        )
        draw = ImageDraw.Draw(sheet)
        draw.text(
            (8, 8),
            f"Pair {index} | pHash distance {pair['phash_distance']} | "
            f"{pair['decision']}",
            fill="black",
        )
        draw.text((8, 30), f"Left: {pair['label_1']} | {pair['source_file_1']}", fill="black")
        draw.text((8, 50), f"Right: {pair['label_2']} | {pair['source_file_2']}", fill="black")
        sheet.save(sheet_dir / f"candidate_{index:04d}.png")
        count += 1
    return count


def nested_counts(
    rows: Sequence[dict[str, Any]], *fields: str
) -> dict[str, Any]:
    if not fields:
        return {"count": len(rows)}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    field = fields[0]
    for row in rows:
        grouped[str(row.get(field, ""))].append(row)
    return {
        key: nested_counts(group_rows, *fields[1:])
        for key, group_rows in sorted(grouped.items())
    }


def alpha_quality_summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    fractions = np.asarray(
        [
            float(row["polygon_alpha_invalid_fraction"])
            for row in rows
            if row.get("polygon_alpha_invalid_fraction") not in ("", None)
        ],
        dtype=np.float64,
    )
    if fractions.size == 0:
        return {
            "measured_rows": 0,
            "any_alpha_invalid_rows": 0,
            "alpha_invalid_gt_0p40_rows": 0,
            "alpha_invalid_eq_0p50_rows": 0,
            "alpha_invalid_gt_0p50_rows": 0,
            "mean": None,
            "median": None,
            "p95": None,
            "maximum": None,
        }
    return {
        "measured_rows": int(fractions.size),
        "any_alpha_invalid_rows": int((fractions > 0).sum()),
        "alpha_invalid_gt_0p40_rows": int((fractions > 0.40).sum()),
        "alpha_invalid_eq_0p50_rows": int(np.isclose(fractions, 0.50).sum()),
        "alpha_invalid_gt_0p50_rows": int((fractions > 0.50).sum()),
        "mean": float(fractions.mean()),
        "median": float(np.median(fractions)),
        "p95": float(np.percentile(fractions, 95)),
        "maximum": float(fractions.max()),
    }


def grouped_alpha_quality(
    rows: Sequence[dict[str, Any]], field: str
) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get(field, ""))].append(row)
    return {
        key: alpha_quality_summary(group_rows)
        for key, group_rows in sorted(grouped.items())
    }


def repeated_group_count(
    rows: Sequence[dict[str, Any]], field: str
) -> int:
    counts = Counter(str(row.get(field, "")) for row in rows)
    return sum(count > 1 for group, count in counts.items() if group)


def summarize(
    config: dict[str, Any],
    rows: Sequence[dict[str, Any]],
    candidate_pairs: Sequence[dict[str, Any]],
    source_summaries: Sequence[dict[str, Any]],
    hashes_requested: bool,
    final_event_audit: dict[str, Any],
) -> dict[str, Any]:
    status_counts = Counter(str(row["eligibility_status"]) for row in rows)
    eligible_count = status_counts["ELIGIBLE"]
    missing_sources = [
        str(source["orthomosaic"])
        for source in source_summaries
        if not source["imagery_present"]
    ]
    unreviewed = [row for row in candidate_pairs if row["decision"] == "unreviewed"]
    if missing_sources:
        status = "IN_PROGRESS"
    elif status_counts["PENDING"] or unreviewed:
        status = "NEEDS_REVIEW"
    elif not 3000 <= eligible_count <= 5000:
        status = "BLOCKED"
    else:
        status = "COMPLETE"
    source_count = len({str(row["source_file"]) for row in rows})
    required_nonempty = (
        "sample_id",
        "building_id",
        "source_file",
        "event",
        "label",
        "polygon_json",
        "crop_geometry_json",
        "exact_duplicate_group",
        "perceptual_duplicate_group",
        "future_split",
    )
    eligible_missing_required = [
        str(row["sample_id"])
        for row in rows
        if row["eligibility_status"] == "ELIGIBLE"
        and any(row.get(field, "") == "" for field in required_nonempty)
    ]
    reasons = Counter()
    for row in rows:
        for field in ("exclusion_reason", "pending_reason"):
            for reason in str(row.get(field, "")).split(";"):
                if reason:
                    reasons[reason] += 1
    return {
        "manifest_id": config["manifest_id"],
        "protocol_id": config["protocol_id"],
        "status": status,
        "phase": 4,
        "future_split_assignment": "UNASSIGNED",
        "raw_row_count": len(rows),
        "eligible_row_count": eligible_count,
        "excluded_row_count": status_counts["EXCLUDED"],
        "pending_row_count": status_counts["PENDING"],
        "configured_source_count": len(config["sources"]),
        "represented_source_count": source_count,
        "missing_imagery_sources": missing_sources,
        "eligible_target_range": [3000, 5000],
        "candidate_pair_count": len(candidate_pairs),
        "exact_duplicate_pair_count": sum(
            bool(row["exact_duplicate"]) for row in candidate_pairs
        ),
        "phash_candidate_pair_count": sum(
            not bool(row["exact_duplicate"]) for row in candidate_pairs
        ),
        "unreviewed_phash_candidate_count": len(unreviewed),
        "confirmed_perceptual_duplicate_pair_count": sum(
            bool(row["confirmed_duplicate"]) and not bool(row["exact_duplicate"])
            for row in candidate_pairs
        ),
        "source_hash_verification_requested": hashes_requested,
        "all_present_source_hashes_verified": hashes_requested
        and all(
            source["annotation"]["hash_verified"]
            and (
                not source["imagery_present"]
                or source["imagery"]["hash_verified"]
            )
            for source in source_summaries
        ),
        "final_event_seal_audit": final_event_audit,
        "checks": {
            "exactly_five_sources_configured": len(config["sources"]) == 5,
            "unique_sample_ids": len(rows)
            == len({str(row["sample_id"]) for row in rows}),
            "all_eligibility_states_valid": all(
                row["eligibility_status"] in ELIGIBILITY_STATES for row in rows
            ),
            "eligible_rows_have_required_fields": not eligible_missing_required,
            "eligible_count_in_target_range": 3000 <= eligible_count <= 5000,
            "all_approved_imagery_present": not missing_sources,
            "all_phash_candidates_reviewed": not unreviewed,
            "final_event_absent": final_event_audit.get("status") == "PASS",
            "future_split_unassigned": all(
                row["future_split"] == "UNASSIGNED" for row in rows
            ),
            "no_augmentation": all(not row["augmentation_applied"] for row in rows),
            "rejected_processing_absent": all(
                not row["dark_rgb_validity_used"]
                and not row["global_auto_contrast_applied"]
                and not row["median_3x3_applied"]
                for row in rows
            ),
        },
        "first_eligible_rows_missing_required_fields": eligible_missing_required[:10],
        "reason_counts": dict(sorted(reasons.items())),
        "quality_summary": {
            "alpha_all_measured_rows": alpha_quality_summary(rows),
            "alpha_by_source": grouped_alpha_quality(rows, "source_file"),
            "alpha_by_event": grouped_alpha_quality(rows, "event"),
            "four_class_alpha_rejected_count": sum(
                "polygon_alpha_invalid_fraction_gt_0p50"
                in str(row.get("exclusion_reason", ""))
                and str(row.get("label", "")) in config["eligible_labels"]
                for row in rows
            ),
            "crop_clipped_to_raster_count": sum(
                row.get("crop_clipped_to_raster") is True for row in rows
            ),
            "repeated_building_group_count": repeated_group_count(
                rows, "building_group_id"
            ),
            "repeated_exact_duplicate_group_count": repeated_group_count(
                rows, "exact_duplicate_group"
            ),
            "repeated_perceptual_duplicate_group_count": repeated_group_count(
                rows, "perceptual_duplicate_group"
            ),
        },
        "distribution_by_status_source_label": nested_counts(
            rows, "eligibility_status", "source_file", "label"
        ),
        "distribution_by_status_event_label": nested_counts(
            rows, "eligibility_status", "event", "label"
        ),
        "sources": list(source_summaries),
    }


def validate_rows_against_final_event(
    rows: Sequence[dict[str, Any]], rules: SealRules
) -> None:
    for row_number, row in enumerate(rows, start=2):
        rendered = {key: str(value) for key, value in row.items()}
        matches = prohibited_references(rendered, rules)
        if matches:
            raise ValueError(
                f"Manifest row {row_number} references sealed final-event data."
            )


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    seal_path = Path(str(config["final_event_seal"]))
    _, rules = load_seal(seal_path)
    validate_config(config, rules)
    reviews = load_reviews(args.review_csv)

    all_rows: list[dict[str, Any]] = []
    all_images: dict[str, np.ndarray] = {}
    source_summaries: list[dict[str, Any]] = []
    for source_spec in config["sources"]:
        rows, images, source_summary = process_source(
            config,
            source_spec,
            args.data_root,
            args.allow_missing_imagery,
            args.verify_source_hashes,
        )
        all_rows.extend(rows)
        all_images.update(images)
        source_summaries.append(source_summary)

    candidate_pairs = assign_duplicate_groups(
        all_rows,
        int(config["duplicate_policy"]["phash_hamming_threshold"]),
        reviews,
    )
    apply_identity_conflict_gates(all_rows)
    validate_rows_against_final_event(all_rows, rules)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "master_manifest.csv"
    write_csv(manifest_path, all_rows, MANIFEST_FIELDS)
    write_csv(args.output_dir / "duplicate_candidates.csv", candidate_pairs)
    write_review_template(
        args.output_dir / "duplicate_review_template.csv", candidate_pairs
    )
    sheets_written = 0
    if args.write_candidate_sheets:
        sheets_written = write_candidate_sheets(
            args.output_dir, candidate_pairs, all_images
        )
    final_event_audit = audit_manifest(manifest_path, rules)
    summary = summarize(
        config,
        all_rows,
        candidate_pairs,
        source_summaries,
        args.verify_source_hashes,
        final_event_audit,
    )
    summary["candidate_review_sheets_written"] = sheets_written
    sheet_dir = args.output_dir / "duplicate_review_candidates"
    summary["candidate_review_sheets_available"] = (
        len(list(sheet_dir.glob("candidate_*.png"))) if sheet_dir.is_dir() else 0
    )
    summary["config_path"] = str(args.config)
    summary["review_csv"] = str(args.review_csv) if args.review_csv else None
    summary["review_csv_sha256"] = (
        sha256_file(args.review_csv) if args.review_csv else None
    )
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(
        {
            "status": summary["status"],
            "raw_rows": summary["raw_row_count"],
            "eligible": summary["eligible_row_count"],
            "excluded": summary["excluded_row_count"],
            "pending": summary["pending_row_count"],
            "missing_imagery_sources": summary["missing_imagery_sources"],
            "unreviewed_phash_candidates": summary[
                "unreviewed_phash_candidate_count"
            ],
            "output_dir": str(args.output_dir),
        },
        indent=2,
        sort_keys=True,
    ))
    return 0 if summary["status"] == "COMPLETE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
