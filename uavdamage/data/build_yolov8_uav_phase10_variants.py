#!/usr/bin/env python3
"""Materialize leakage-identical phase-10 YOLO UAV geometry variants."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import rasterio
from PIL import Image, ImageDraw, ImageFont

from uavdamage._logging import get_logger
from uavdamage._paths import ROOT
from uavdamage.data.build_yolov8_uav_dataset import (
    Bounds,
    normalized_polygon,
    overlay_sample,
    parse_yolo_label,
    polygon_area,
    rasterize_polygon,
    render_validity,
    write_dataset_yaml,
)
from uavdamage.data.build_yolov8_uav_master_manifest import (
    alpha_band_index,
    clip_bounds,
    polygon_alpha_statistics,
    render_crop,
)
from uavdamage.experiments.preprocessing.run_uav_p05_polygon_alignment_experiment import (
    choose_nearest_adjustment,
    load_and_validate_adjustments,
    translate_polygon,
)
from uavdamage.validity.validate_yolov8_uav_final_event_seal import audit_manifest, load_seal

logger = get_logger(__name__)


DEFAULT_CONFIG = ROOT / "configs/yolov8_uav_phase10.json"
CLASSES = [
    {"id": 0, "name": "no damage", "slug": "no_damage"},
    {"id": 1, "name": "minor damage", "slug": "minor_damage"},
    {"id": 2, "name": "major damage", "slug": "major_damage"},
    {"id": 3, "name": "destroyed", "slug": "destroyed"},
]
PIL_BILINEAR = Image.Resampling.BILINEAR if hasattr(Image, "Resampling") else Image.BILINEAR
CLASS_COLORS = {
    0: (46, 204, 113),
    1: (52, 152, 219),
    2: (243, 156, 18),
    3: (231, 76, 60),
}
BASE_FIELDS = (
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
VARIANT_FIELDS = (
    "variant_id",
    "geometry_variant",
    "context_margin_fraction",
    "oracle_treatment_applied",
    "oracle_adjustment_index",
    "oracle_adjustment_dx_pixels",
    "oracle_adjustment_dy_pixels",
    "oracle_nearest_distance_pixels",
)


class Phase10BuildError(RuntimeError):
    """Raised when a phase-10 variant cannot preserve the frozen comparison."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise Phase10BuildError(message)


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
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    require(config["phase"] == 10, "Unexpected phase")
    require(
        config["status"]
        in {"IN_PROGRESS", "NEEDS_DECISION", "APPROVED_INITIAL_SCREEN", "COMPLETE"},
        "Phase 10 is neither active nor complete",
    )
    require(config["protocol_id"] == "Y8-UAV-PROTOCOL-v1", "Protocol changed")
    require(config["baseline_experiment_id"] == "Y8-UAV-B00", "Baseline changed")
    require(config["expected_counts"] == {
        "train": 2270,
        "validation": 972,
        "total": 3242,
        "sources": 5,
        "validation_source_class_cells": 20,
    }, "Frozen effective counts changed")
    require(config["resolution_audit"]["candidate_input_sizes"] == [128, 160, 192, 256], "Resolution audit changed")
    require(config["variants"]["margin_10"]["context_margin_fraction"] == 0.1, "Margin changed")
    require(config["variants"]["oracle_partial"]["role"].startswith("diagnostic only"), "Oracle role changed")
    return config


def bounds_from_master(row: Mapping[str, str]) -> Bounds:
    return Bounds(
        int(row["crop_min_x"]),
        int(row["crop_min_y"]),
        int(row["crop_max_x"]),
        int(row["crop_max_y"]),
    )


def polygon_bounds(points: Sequence[tuple[float, float]]) -> Bounds:
    return Bounds(
        math.floor(min(point[0] for point in points)),
        math.floor(min(point[1] for point in points)),
        math.ceil(max(point[0] for point in points)),
        math.ceil(max(point[1] for point in points)),
    )


def expanded_bounds(bounds: Bounds, fraction: float, width: int, height: int) -> tuple[Bounds, bool]:
    margin_x = int(math.ceil(bounds.width * fraction))
    margin_y = int(math.ceil(bounds.height * fraction))
    requested = Bounds(
        bounds.min_x - margin_x,
        bounds.min_y - margin_y,
        bounds.max_x + margin_x,
        bounds.max_y + margin_y,
    )
    clipped = clip_bounds(requested, width, height)
    require(clipped is not None, "Expanded crop is outside the raster")
    return clipped, clipped != requested


def variant_geometry(
    variant: Mapping[str, Any],
    source: rasterio.io.DatasetReader,
    master_row: Mapping[str, str],
    adjustments_by_source: Mapping[str, Sequence[Any]],
) -> tuple[tuple[tuple[float, float], ...], Bounds, dict[str, Any]]:
    raw_points = tuple(tuple(float(value) for value in point) for point in json.loads(master_row["polygon_json"]))
    original_bounds = bounds_from_master(master_row)
    geometry = str(variant["geometry"])
    metadata = {
        "oracle_treatment_applied": False,
        "oracle_adjustment_index": "",
        "oracle_adjustment_dx_pixels": "",
        "oracle_adjustment_dy_pixels": "",
        "oracle_nearest_distance_pixels": "",
        "source_crop_clipped_to_raster": str(master_row["crop_clipped_to_raster"]).casefold() == "true",
    }
    if geometry == "original_polygon_0pct":
        return raw_points, original_bounds, metadata
    if geometry in {"original_polygon_margin_10pct", "original_polygon_margin_fraction"}:
        # ``original_polygon_margin_fraction`` is the same code path with the
        # margin read from the variant instead of fixed at 10 percent. It was
        # added for the phase-11 combined margin x resolution candidate and
        # changes nothing for the existing phase-10 variants.
        bounds, clipped = expanded_bounds(
            original_bounds,
            float(variant["context_margin_fraction"]),
            source.width,
            source.height,
        )
        metadata["source_crop_clipped_to_raster"] = clipped
        return raw_points, bounds, metadata
    if geometry == "manual_corrected_polygon_where_locally_available":
        source_name = str(master_row["source_file"])
        if source_name not in adjustments_by_source:
            return raw_points, original_bounds, metadata
        adjustment, distance, _direct = choose_nearest_adjustment(
            raw_points, adjustments_by_source[source_name]
        )
        corrected = translate_polygon(raw_points, adjustment.dx, adjustment.dy)
        requested = polygon_bounds(corrected)
        clipped = clip_bounds(requested, source.width, source.height)
        require(clipped is not None, f"Corrected polygon is outside the raster: {master_row['sample_id']}")
        metadata.update(
            {
                "oracle_treatment_applied": True,
                "oracle_adjustment_index": adjustment.index,
                "oracle_adjustment_dx_pixels": adjustment.dx,
                "oracle_adjustment_dy_pixels": adjustment.dy,
                "oracle_nearest_distance_pixels": distance,
                "source_crop_clipped_to_raster": clipped != requested,
            }
        )
        return corrected, clipped, metadata
    raise Phase10BuildError(f"Unsupported phase-10 geometry: {geometry}")


def materialize_one(
    variant: Mapping[str, Any],
    source: rasterio.io.DatasetReader,
    master_row: Mapping[str, str],
    baseline_row: Mapping[str, str],
    output_root: Path,
    adjustments_by_source: Mapping[str, Sequence[Any]],
) -> dict[str, Any]:
    sample_id = baseline_row["sample_id"]
    role = baseline_row["future_split"]
    role_dir = baseline_row["dataset_role"]
    input_size = int(variant["input_size"])
    points, bounds, metadata = variant_geometry(variant, source, master_row, adjustments_by_source)
    normalized = normalized_polygon(points, bounds, input_size)
    label_text = str(baseline_row["class_id"]) + " " + " ".join(
        f"{value:.10f}" for point in normalized for value in point
    ) + "\n"
    parsed_class, parsed_points = parse_yolo_label(label_text)
    require(parsed_class == int(baseline_row["class_id"]), "Damage class changed")

    image = render_crop(source, bounds, input_size)
    validity = render_validity(source, bounds, input_size)
    require(image.shape == (input_size, input_size, 3), "Wrong RGB shape")
    require(validity.shape == (input_size, input_size), "Wrong validity shape")
    require(np.all(image[~validity] == 0), "Alpha-invalid or padded RGB is not black")
    alpha_stats = polygon_alpha_statistics(source, points, bounds)
    invalid_fraction = float(alpha_stats["polygon_alpha_invalid_fraction"])
    require(invalid_fraction <= 0.5, f"Variant crosses the UAV-P01 rejection boundary: {sample_id}")

    image_rel = Path("dataset/images") / role_dir / f"{sample_id}.png"
    label_rel = Path("dataset/labels") / role_dir / f"{sample_id}.txt"
    validity_rel = Path("dataset/validity") / role_dir / f"{sample_id}.valid.png"
    image_path = output_root / image_rel
    label_path = output_root / label_rel
    validity_path = output_root / validity_rel
    for path in (image_path, label_path, validity_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image, mode="RGB").save(image_path, format="PNG", compress_level=9)
    label_path.write_text(label_text, encoding="utf-8")
    Image.fromarray(validity.astype(np.uint8) * 255, mode="L").save(
        validity_path, format="PNG", compress_level=9
    )

    target = rasterize_polygon(parsed_points, input_size)
    polygon_pixels = int(target.sum())
    supervised = int(np.logical_and(target, validity).sum())
    require(polygon_pixels > 0 and supervised > 0, "Variant target has no supervised pixels")
    xs = [point[0] for point in parsed_points]
    ys = [point[1] for point in parsed_points]
    raw_digest = hashlib.sha256(image.tobytes()).hexdigest()
    expected_digest = (
        baseline_row["image_raw_sha256"]
        if int(variant["input_size"]) == 96
        and variant["geometry"] == "original_polygon_0pct"
        else ""
    )
    if expected_digest:
        require(raw_digest == expected_digest, "96x96 reference rendering changed")
    return {
        "sample_id": sample_id,
        "future_split": role,
        "dataset_role": role_dir,
        "source_file": baseline_row["source_file"],
        "event": baseline_row["event"],
        "label": baseline_row["label"],
        "class_id": int(baseline_row["class_id"]),
        "building_id": baseline_row["building_id"],
        "building_group_id": baseline_row["building_group_id"],
        "split_group_id": baseline_row["split_group_id"],
        "image_path": image_rel.as_posix(),
        "label_path": label_rel.as_posix(),
        "validity_path": validity_rel.as_posix(),
        "image_file_sha256": sha256_file(image_path),
        "image_raw_sha256": raw_digest,
        "expected_image_raw_sha256": expected_digest,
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
        "supervised_polygon_pixel_count": supervised,
        "ignored_polygon_pixel_count": polygon_pixels - supervised,
        "rendered_polygon_invalid_fraction": (polygon_pixels - supervised) / polygon_pixels,
        "valid_pixel_count": int(validity.sum()),
        "valid_pixel_fraction": float(validity.mean()),
        "source_crop_width": bounds.width,
        "source_crop_height": bounds.height,
        "source_crop_clipped_to_raster": metadata["source_crop_clipped_to_raster"],
        "native_polygon_alpha_invalid_fraction": invalid_fraction,
        "augmentation_applied": False,
        "dark_rgb_validity_used": False,
        "global_auto_contrast_applied": False,
        "median_3x3_applied": False,
        "variant_id": variant["variant_id"],
        "geometry_variant": variant["geometry"],
        "context_margin_fraction": variant["context_margin_fraction"],
        "oracle_treatment_applied": metadata["oracle_treatment_applied"],
        "oracle_adjustment_index": metadata["oracle_adjustment_index"],
        "oracle_adjustment_dx_pixels": metadata["oracle_adjustment_dx_pixels"],
        "oracle_adjustment_dy_pixels": metadata["oracle_adjustment_dy_pixels"],
        "oracle_nearest_distance_pixels": metadata["oracle_nearest_distance_pixels"],
    }


def combined_dataset_fingerprint(rows: Sequence[Mapping[str, Any]]) -> str:
    digest = hashlib.sha256()
    for row in sorted(rows, key=lambda item: str(item["sample_id"])):
        for field in ("sample_id", "future_split", "image_file_sha256", "label_sha256", "validity_sha256"):
            digest.update(str(row[field]).encode("utf-8"))
            digest.update(b"\0")
    return digest.hexdigest()


def write_visual_comparison(
    config: Mapping[str, Any], variant: Mapping[str, Any], output_root: Path, rows: Sequence[Mapping[str, Any]]
) -> Path:
    visual_rows = read_csv(project_path(config["baseline_visual_manifest"]))
    sample_ids = [row["sample_id"] for row in visual_rows]
    baseline_rows = {
        row["sample_id"]: row for row in read_csv(project_path(config["baseline_materialized_manifest"]))
    }
    variant_rows = {str(row["sample_id"]): row for row in rows}
    require(
        set(sample_ids) <= baseline_rows.keys() and set(sample_ids) <= variant_rows.keys(),
        "Visual sample changed",
    )
    tile = 180
    header = 78
    label_width = 260
    canvas = Image.new("RGB", (label_width + tile * 2, header + tile * len(sample_ids)), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text(
        (10, 10), f"Phase 10 - same 20 validation buildings - {variant['variant_id']}", fill="black", font=font
    )
    draw.text((label_width + 55, 42), "Baseline 96 / 0%", fill="black", font=font)
    draw.text((label_width + tile + 55, 42), "Candidate", fill="black", font=font)
    baseline_root = project_path(config["baseline_materialized_manifest"]).parent
    for index, sample_id in enumerate(sample_ids):
        top = header + index * tile
        base = overlay_sample(baseline_root, baseline_rows[sample_id], CLASS_COLORS, scale=1).resize(
            (tile, tile), PIL_BILINEAR
        )
        candidate = overlay_sample(output_root, variant_rows[sample_id], CLASS_COLORS, scale=1).resize(
            (tile, tile), PIL_BILINEAR
        )
        canvas.paste(base, (label_width, top))
        canvas.paste(candidate, (label_width + tile, top))
        vr = visual_rows[index]
        treated = variant_rows[sample_id]["oracle_treatment_applied"]
        label = f"{vr['source_file'][:30]}\n{vr['label']}\n{sample_id[:10]}"
        if variant["geometry"].startswith("manual_"):
            label += f"\noracle applied: {treated}"
        draw.multiline_text((8, top + 55), label, fill="black", font=font, spacing=3)
    path = output_root / "visual_comparison.png"
    canvas.save(path, optimize=False)
    return path


def validate_frozen_inputs(
    config: Mapping[str, Any],
) -> tuple[list[dict[str, str]], dict[str, dict[str, str]], dict[str, Any]]:
    baseline_path = project_path(config["baseline_materialized_manifest"])
    require(
        sha256_file(baseline_path) == config["expected_baseline_manifest_sha256"], "Baseline manifest changed"
    )
    baseline_rows = read_csv(baseline_path)
    expected = config["expected_counts"]
    require(len(baseline_rows) == expected["total"], "Effective row count changed")
    require(
        Counter(row["future_split"] for row in baseline_rows)
        == {"TRAIN": expected["train"], "VALIDATION": expected["validation"]},
        "Split counts changed",
    )
    require(len({row["source_file"] for row in baseline_rows}) == expected["sources"], "Source count changed")
    require(
        len(
            {
                (row["source_file"], row["class_id"])
                for row in baseline_rows
                if row["future_split"] == "VALIDATION"
            }
        )
        == expected["validation_source_class_cells"],
        "Validation cells changed",
    )
    master_rows = {row["sample_id"]: row for row in read_csv(project_path(config["master_manifest"]))}
    require(
        set(row["sample_id"] for row in baseline_rows) <= master_rows.keys(),
        "Baseline identity is absent from master manifest",
    )
    summary = json.loads(project_path(config["baseline_dataset_summary"]).read_text(encoding="utf-8"))
    require(
        summary["effective_assignment_fingerprint_sha256"] == config["expected_effective_assignment_sha256"],
        "Effective split fingerprint changed",
    )
    return baseline_rows, master_rows, summary


def _geometry_by_role(materialized, variant):
    """Compute resizing counts and mean canvas coverage for each split role."""
    geometry_by_role = {}
    for role in ("TRAIN", "VALIDATION"):
        selected = [row for row in materialized if row["future_split"] == role]
        long_sides = [max(int(row["source_crop_width"]), int(row["source_crop_height"])) for row in selected]
        geometry_by_role[role] = {
            "rows": len(selected),
            "downsampled_rows": sum(value > int(variant["input_size"]) for value in long_sides),
            "upsampled_rows": sum(value < int(variant["input_size"]) for value in long_sides),
            "median_native_long_side": float(np.median(long_sides)),
            "mean_polygon_canvas_fraction": float(
                np.mean([float(row["polygon_area_fraction"]) for row in selected])
            ),
            "mean_valid_canvas_fraction": float(
                np.mean([float(row["valid_pixel_fraction"]) for row in selected])
            ),
        }
    return geometry_by_role


def run(config_path: Path, data_root: Path, variant_name: str) -> dict[str, Any]:
    config = load_config(config_path)
    require(
        config["status"] != "COMPLETE",
        "Phase 10 is complete; rebuilding phase-10 variants is blocked",
    )
    require(variant_name in config["variants"], f"Unknown phase-10 variant: {variant_name}")
    variant = config["variants"][variant_name]
    output_root = project_path(config["output_root"]) / variant_name
    require(not output_root.exists(), f"Refusing to overwrite existing variant: {output_root}")
    temporary = output_root.with_name(output_root.name + ".tmp")
    require(not temporary.exists(), f"Temporary output already exists: {temporary}")

    baseline_rows, master_rows, baseline_summary = validate_frozen_inputs(config)
    master_config = json.loads(project_path(config["master_manifest_config"]).read_text(encoding="utf-8"))
    source_specs = {row["orthomosaic"]: row for row in master_config["sources"]}
    require(set(source_specs) == {row["source_file"] for row in baseline_rows}, "Approved source set changed")
    adjustments_by_source: dict[str, Sequence[Any]] = {}
    alignment_metadata: dict[str, Any] = {"status": "NOT_APPLICABLE"}
    if variant["geometry"] == "manual_corrected_polygon_where_locally_available":
        all_adjustments, alignment_metadata = load_and_validate_adjustments(data_root)
        adjustments_by_source = {
            source: all_adjustments[source] for source in variant["covered_sources"]
        }
        require(set(adjustments_by_source) == set(variant["covered_sources"]), "Oracle coverage changed")

    temporary.mkdir(parents=True)
    materialized: list[dict[str, Any]] = []
    source_fingerprints: list[dict[str, Any]] = []
    rows_by_source: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in baseline_rows:
        rows_by_source[row["source_file"]].append(row)
    try:
        for source_name in sorted(rows_by_source):
            spec = source_specs[source_name]
            source_path = data_root / spec["imagery_path"]
            require(source_path.is_file(), f"Missing approved source: {source_path}")
            require(
                source_path.stat().st_size == int(spec["imagery_size_bytes"]), f"Source size changed: {source_name}"
            )
            digest = sha256_file(source_path)
            require(digest == spec["imagery_sha256"], f"Source SHA-256 changed: {source_name}")
            source_fingerprints.append(
                {"source_file": source_name, "size_bytes": source_path.stat().st_size, "sha256": digest}
            )
            with rasterio.open(source_path) as source:
                alpha_band_index(source)
                for index, baseline_row in enumerate(
                    sorted(rows_by_source[source_name], key=lambda item: item["sample_id"]), start=1
                ):
                    result = materialize_one(
                        variant,
                        source,
                        master_rows[baseline_row["sample_id"]],
                        baseline_row,
                        temporary,
                        adjustments_by_source,
                    )
                    materialized.append(result)
                    if index % 200 == 0 or index == len(rows_by_source[source_name]):
                        logger.info(
                            f"{variant_name}: {source_name} {index}/{len(rows_by_source[source_name])}",
                            extra={"flush": True},
                        )
        materialized.sort(key=lambda row: str(row["sample_id"]))
        require(
            [row["sample_id"] for row in materialized] == sorted(row["sample_id"] for row in baseline_rows),
            "Variant identities changed",
        )
        manifest_path = temporary / "materialized_manifest.csv"
        write_csv(manifest_path, materialized)
        dataset_yaml = write_dataset_yaml(
            temporary / "dataset",
            CLASSES,
            output_root / "dataset",
        )
        seal, rules = load_seal(project_path(config["final_event_seal"]))
        final_event_audit = audit_manifest(manifest_path, rules)
        require(final_event_audit["sealed_references"] == 0, "Final event entered a phase-10 variant")
        train = [row for row in materialized if row["future_split"] == "TRAIN"]
        validation = [row for row in materialized if row["future_split"] == "VALIDATION"]
        for field in ("sample_id", "building_group_id", "split_group_id"):
            require(not {row[field] for row in train} & {row[field] for row in validation}, f"Leakage in {field}")
        oracle_counts = Counter(str(row["oracle_treatment_applied"]) for row in materialized)
        geometry_by_role = _geometry_by_role(materialized, variant)
        fingerprint = combined_dataset_fingerprint(materialized)
        summary = {
            "phase": 10,
            "status": "PASS",
            "variant_name": variant_name,
            "variant": variant,
            "dataset_id": variant["dataset_id"],
            "core_dataset_fingerprint_sha256": fingerprint,
            "effective_assignment_fingerprint_sha256": config["expected_effective_assignment_sha256"],
            "materialized_manifest_sha256": sha256_file(manifest_path),
            "dataset_yaml_sha256": sha256_file(dataset_yaml),
            "counts": {"train": len(train), "validation": len(validation), "total": len(materialized)},
            "geometry_by_role": geometry_by_role,
            "oracle_treatment_counts": dict(oracle_counts),
            "alignment_metadata": alignment_metadata,
            "source_fingerprints": source_fingerprints,
            "final_event_seal_id": seal["seal_id"],
            "final_event_audit": final_event_audit,
            "baseline_core_dataset_fingerprint_sha256": baseline_summary["core_dataset_fingerprint_sha256"],
            "checks": {
                "same_3242_sample_ids": True,
                "same_2270_972_roles": True,
                "same_building_and_split_groups": True,
                "zero_cross_role_sample_building_and_split_groups": True,
                "all_five_source_hashes_match": len(source_fingerprints) == 5,
                "zero_augmentation": all(not row["augmentation_applied"] for row in materialized),
                "rejected_processing_absent": all(
                    not row["dark_rgb_validity_used"]
                    and not row["global_auto_contrast_applied"]
                    and not row["median_3x3_applied"]
                    for row in materialized
                ),
                "uav_p01_boundary_preserved": max(
                    float(row["native_polygon_alpha_invalid_fraction"]) for row in materialized
                )
                <= 0.5,
                "all_invalid_rgb_black": True,
                "zero_empty_targets": min(int(row["supervised_polygon_pixel_count"]) for row in materialized) > 0,
                "zero_final_event_references": final_event_audit["sealed_references"] == 0,
                "zero_final_event_source_reads": True,
            },
            "limitations": [
                "Validation remains within five known sources.",
                "Centered one-building crops do not demonstrate free orthomosaic detection.",
                "Hurricane Laura remained sealed and was not read.",
                "The partial Oracle is unavailable for two of five sources and cannot become an "
                "automatic production KEEP.",
            ],
        }
        require(all(summary["checks"].values()), "A phase-10 dataset check failed")
        write_json(temporary / "summary.json", summary)
        visual_path = write_visual_comparison(config, variant, temporary, materialized)
        summary["visual_comparison"] = str(output_root / visual_path.name)
        write_json(temporary / "summary.json", summary)
        temporary.replace(output_root)
        logger.info(
            json.dumps({"status": "PASS", "variant": variant_name, "output": str(output_root)}), extra={"flush": True}
        )
        return summary
    except Exception:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run(args.config, args.data_root, args.variant)


if __name__ == "__main__":
    main()
