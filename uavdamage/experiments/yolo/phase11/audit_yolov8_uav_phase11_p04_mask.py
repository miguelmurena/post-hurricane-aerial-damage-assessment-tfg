#!/usr/bin/env python3
"""Audit Y8-UAV-P04-MASK without loading a model or running an epoch."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont, __version__ as PILLOW_VERSION

from uavdamage._logging import get_logger
from uavdamage._paths import ROOT
from uavdamage.experiments.yolo.phase11.yolov8_uav_phase11_p04_mask import (
    CANONICAL_ALIAS,
    FINAL_EVENT,
    VARIANT_ID,
    apply_masked_building,
    building_mask_from_yolo_label,
    validate_profile,
)

logger = get_logger(__name__)


DEFAULT_CONFIG = ROOT / "configs/yolov8_uav_phase11_p04_mask.json"
STATE_PATH = (
    ROOT
    / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json"
)
PIL_BILINEAR = getattr(Image, "Resampling", Image).BILINEAR
CLASS_COLORS = {
    "no damage": (55, 126, 184),
    "minor damage": (230, 159, 0),
    "major damage": (213, 94, 0),
    "destroyed": (204, 18, 63),
}


class P04MaskAuditError(RuntimeError):
    """Raised when a no-training P04 mask gate fails."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise P04MaskAuditError(message)


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    require(bool(rows), f"Cannot write empty P04 mask audit CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    require(all(list(row) == fields for row in rows), "P04 audit fields changed")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def quantiles(values: Sequence[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    require(array.size > 0 and np.isfinite(array).all(), "Cannot summarize values")
    return {
        "minimum": float(np.min(array)),
        "q25": float(np.quantile(array, 0.25)),
        "median": float(np.median(array)),
        "q75": float(np.quantile(array, 0.75)),
        "maximum": float(np.max(array)),
        "mean": float(np.mean(array)),
    }


def grouped_summary(
    records: Sequence[Mapping[str, Any]], field: str
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key in sorted({str(record[field]) for record in records}):
        selected = [record for record in records if str(record[field]) == key]
        result[key] = {
            "samples": len(selected),
            "changed_samples": sum(bool(record["changed"]) for record in selected),
            "valid_exterior_pixel_fraction": quantiles(
                [float(record["valid_exterior_pixel_fraction"]) for record in selected]
            ),
            "removed_context_pixel_fraction": quantiles(
                [float(record["removed_context_pixel_fraction"]) for record in selected]
            ),
            "mean_absolute_rgb_difference": quantiles(
                [float(record["mean_absolute_rgb_difference"]) for record in selected]
            ),
        }
    return result


def validate_shared_evidence(shared: Mapping[str, Any]) -> None:
    """Recheck the reusable phase-11 population and final-event gates."""

    require(
        shared.get("experiment_family_id") == "Y8-UAV-REGISTRY-REPEAT-v1",
        "Shared experiment family changed",
    )
    require(shared.get("phase") == 11, "Shared phase changed")
    require(
        shared.get("protocol_id") == "Y8-UAV-PROTOCOL-v1",
        "Shared protocol changed",
    )
    require(
        shared.get("population")
        == {
            "sources": 5,
            "total": 3242,
            "train": 2270,
            "validation": 972,
            "validation_source_class_cells": 20,
        },
        "Shared population changed",
    )
    leakage = shared.get("leakage_and_final_event", {})
    require(leakage.get("same_frozen_population") is True, "Population is not frozen")
    require(leakage.get("same_train_validation_roles") is True, "Roles changed")
    require(leakage.get("cross_role_group_overlap") == 0, "Shared leakage gate failed")
    require(leakage.get("materialized_augmentation_rows") == 0, "B00 has augmentation")
    require(
        leakage.get("final_event_seal_id") == "Y8-UAV-FINAL-EVENT-SEAL-v1",
        "Laura seal changed",
    )
    require(leakage.get("sealed_references") == 0, "Laura reference gate failed")
    require(leakage.get("final_event_source_reads") == 0, "Laura read gate failed")


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    require(config["candidate_id"] == VARIANT_ID, "Wrong active P04 candidate")
    require(config["canonical_alias"] == CANONICAL_ALIAS, "P04 canonical alias changed")
    require(
        config["status"] == "NO_TRAINING_CANDIDATE_AUDIT_AUTHORIZED",
        "P04 no-training scope changed",
    )
    require(config["definition_approved"] is True, "P04 definition is not approved")
    require(config["timing_epoch_authorized"] is False, "Timing was authorized silently")
    require(
        config["scientific_training_authorized"] is False,
        "P04 scientific training was authorized silently",
    )
    require(
        config["candidate_metrics_may_be_viewed"] is False,
        "P04 model metrics may be viewed",
    )
    require(
        config["next_candidate_preparation_authorized"] is False,
        "A later P04 candidate was authorized silently",
    )
    require(
        PILLOW_VERSION == config["environment"]["required_pillow_version"],
        "P04 Pillow rasterizer version changed",
    )
    validate_profile(config["profile"])
    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    current = state["current_candidate"]
    require(current["logical_id"] == VARIANT_ID, "P04 mask is not current")
    require(current["definition_approved"] is True, "State has not approved P04 mask")
    require(current["timing_epoch_authorized"] is False, "State authorizes timing")
    require(
        current["scientific_training_authorized"] is False,
        "State authorizes scientific training",
    )
    require(
        state["next_candidate_locked_until_current_closure"] is True,
        "Later candidate is unlocked",
    )
    require(
        state["next_candidate_preparation_authorized"] is False,
        "Later candidate preparation is authorized",
    )
    return config


def load_inputs(
    config: Mapping[str, Any],
) -> tuple[list[dict[str, str]], dict[str, dict[str, str]], Path, int]:
    dataset = config["dataset"]
    manifest_path = project_path(dataset["materialized_manifest"])
    master_path = project_path(dataset["master_manifest"])
    require(
        sha256_file(manifest_path) == dataset["expected_materialized_manifest_sha256"],
        "P04 materialized manifest changed",
    )
    require(
        sha256_file(master_path) == dataset["expected_master_manifest_sha256"],
        "P04 master manifest changed",
    )
    rows = read_csv(manifest_path)
    counts = Counter(row["future_split"] for row in rows)
    require(counts == {"TRAIN": 2270, "VALIDATION": 972}, "P04 split counts changed")
    require(len(rows) == 3242, "P04 effective population changed")
    require(len({row["source_file"] for row in rows}) == 5, "P04 source count changed")
    require(
        len(
            {
                (row["source_file"], row["class_id"])
                for row in rows
                if row["future_split"] == "VALIDATION"
            }
        )
        == 20,
        "P04 validation source/class coverage changed",
    )
    require(all(row["event"] != FINAL_EVENT for row in rows), "Laura entered P04")
    require(all(row["augmentation_applied"] == "False" for row in rows), "B00 has augmentation")
    require(
        all(row["dark_rgb_validity_used"] == "False" for row in rows),
        "Rejected P00 entered P04",
    )
    require(
        all(row["global_auto_contrast_applied"] == "False" for row in rows),
        "Rejected P02 entered P04",
    )
    require(
        all(row["median_3x3_applied"] == "False" for row in rows),
        "Rejected P03 entered P04",
    )
    train = [row for row in rows if row["future_split"] == "TRAIN"]
    validation = [row for row in rows if row["future_split"] == "VALIDATION"]
    overlap_count = 0
    for field in ("sample_id", "building_id", "building_group_id", "split_group_id"):
        overlap = {row[field] for row in train} & {row[field] for row in validation}
        require(not overlap, f"P04 leakage in {field}")
        overlap_count += len(overlap)
    master = {row["sample_id"]: row for row in read_csv(master_path)}
    require({row["sample_id"] for row in rows} <= master.keys(), "P04 sample missing from master")
    for field in ("exact_duplicate_group", "perceptual_duplicate_group"):
        train_groups = {master[row["sample_id"]][field] for row in train}
        validation_groups = {master[row["sample_id"]][field] for row in validation}
        overlap = train_groups & validation_groups
        require(not overlap, f"P04 duplicate leakage in {field}")
        overlap_count += len(overlap)
    summary = json.loads(project_path(dataset["dataset_summary"]).read_text(encoding="utf-8"))
    require(
        summary["core_dataset_fingerprint_sha256"] == dataset["expected_dataset_sha256"],
        "P04 dataset fingerprint changed",
    )
    require(
        summary["effective_assignment_fingerprint_sha256"]
        == dataset["expected_effective_assignment_sha256"],
        "P04 assignment fingerprint changed",
    )
    return rows, master, manifest_path.parent, overlap_count


def load_b00(
    row: Mapping[str, str], dataset_root: Path
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    image_path = dataset_root / row["image_path"]
    validity_path = dataset_root / row["validity_path"]
    label_path = dataset_root / row["label_path"]
    require(sha256_file(image_path) == row["image_file_sha256"], "B00 image hash changed")
    require(sha256_file(validity_path) == row["validity_sha256"], "B00 validity hash changed")
    require(sha256_file(label_path) == row["label_sha256"], "B00 label hash changed")
    building = building_mask_from_yolo_label(label_path.read_text(encoding="utf-8"))
    image = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)
    valid = np.asarray(Image.open(validity_path).convert("L"), dtype=np.uint8) > 0
    require(image.shape == (96, 96, 3), "B00 RGB shape changed")
    require(valid.shape == (96, 96), "B00 validity shape changed")
    require(bool(np.all(image[~valid] == 0)), "B00 invalid RGB is not black")
    require(
        hashlib.sha256(image.tobytes()).hexdigest() == row["image_raw_sha256"],
        "B00 raw RGB hash changed",
    )
    return image, valid, building


def sample_record(
    row: Mapping[str, str],
    b00: np.ndarray,
    valid: np.ndarray,
    building: np.ndarray,
    candidate: np.ndarray,
) -> dict[str, Any]:
    valid_building = valid & building
    valid_exterior = valid & ~building
    require(bool(valid_building.any()), "P04 building has no valid rendered pixels")
    changed = np.any(candidate != b00, axis=2)
    require(not bool((changed & building).any()), "P04 changed a building pixel")
    require(not bool((changed & ~valid).any()), "P04 changed an invalid pixel")
    removed = changed & valid_exterior
    before_values = b00[valid]
    after_values = candidate[valid]
    return {
        "sample_id": row["sample_id"],
        "source_file": row["source_file"],
        "event": row["event"],
        "label": row["label"],
        "future_split": row["future_split"],
        "valid_pixels": int(valid.sum()),
        "valid_building_pixels": int(valid_building.sum()),
        "stored_build_time_polygon_pixels": int(row["polygon_mask_pixel_count"]),
        "current_frozen_label_polygon_pixels": int(building.sum()),
        "stored_polygon_pixel_count_delta": int(
            building.sum() - int(row["polygon_mask_pixel_count"])
        ),
        "valid_exterior_pixels": int(valid_exterior.sum()),
        "valid_building_pixel_fraction": float(valid_building.sum() / valid.sum()),
        "valid_exterior_pixel_fraction": float(valid_exterior.sum() / valid.sum()),
        "changed": bool(removed.any()),
        "removed_context_pixels": int(removed.sum()),
        "removed_context_pixel_fraction": float(
            removed.sum() / valid_exterior.sum() if valid_exterior.any() else 0.0
        ),
        "mean_absolute_rgb_difference": float(
            np.mean(np.abs(after_values.astype(np.int16) - before_values.astype(np.int16)))
        ),
        "maximum_building_rgb_difference": int(
            np.max(
                np.abs(
                    candidate[valid_building].astype(np.int16)
                    - b00[valid_building].astype(np.int16)
                )
            )
        ),
        "exterior_nonblack_pixels_after": int(
            np.any(candidate[valid_exterior] != 0, axis=1).sum()
        ),
        "invalid_rgb_nonblack_pixels": int(
            np.any(candidate[~valid] != 0, axis=1).sum()
        ),
    }


def tile(image: np.ndarray, caption: str, color: tuple[int, int, int]) -> Image.Image:
    size = 128
    base = Image.fromarray(image, mode="RGB").resize((size, size), PIL_BILINEAR)
    canvas = Image.new("RGB", (size, size + 24), "white")
    canvas.paste(base, (0, 0))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, size - 1, size - 1), outline=color, width=2)
    draw.text((3, size + 4), caption[:24], fill="black", font=ImageFont.load_default())
    return canvas


def create_visual(
    path: Path,
    visual_rows: Sequence[Mapping[str, str]],
    images: Mapping[str, tuple[np.ndarray, np.ndarray]],
    effects: Mapping[str, Mapping[str, Any]],
) -> None:
    tile_width, tile_height = 128, 152
    label_width = 210
    header_height = 58
    columns = ("B00 context", "P04 masked", "removed context")
    canvas = Image.new(
        "RGB",
        (label_width + len(columns) * tile_width, header_height + len(visual_rows) * tile_height),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((8, 8), "Y8-UAV-P04-MASK - same 20 TRAIN buildings", fill="black", font=font)
    for index, column in enumerate(columns):
        draw.text((label_width + index * tile_width + 3, 36), column, fill="black", font=font)
    for row_index, row in enumerate(visual_rows):
        sample_id = row["sample_id"]
        b00, candidate = images[sample_id]
        effect = effects[sample_id]
        removed = np.clip(
            b00.astype(np.int16) - candidate.astype(np.int16), 0, 255
        ).astype(np.uint8)
        color = CLASS_COLORS[row["label"]]
        row_tiles = (
            tile(b00, "B00", color),
            tile(candidate, "outside=black", color),
            tile(removed, f"removed={effect['removed_context_pixel_fraction']:.1%}", color),
        )
        top = header_height + row_index * tile_height
        label = f"{row['source_file'][:24]}\n{row['label']}\n{sample_id[:8]}"
        draw.multiline_text((5, top + 38), label, fill="black", font=font, spacing=3)
        for column_index, value in enumerate(row_tiles):
            canvas.paste(value, (label_width + column_index * tile_width, top))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args()


def _measure_mask_effects(rows, master, dataset_root, visual_ids):
    """Apply the mask treatment and collect repeatability, timing and visual evidence."""
    records: list[dict[str, Any]] = []
    visual_images: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    determinism_failures = 0
    start = time.perf_counter()
    transform_seconds = 0.0
    for index, row in enumerate(rows, start=1):
        master_row = master[row["sample_id"]]
        require(master_row["event"] != FINAL_EVENT, "Laura entered P04")
        b00, valid, building = load_b00(row, dataset_root)
        apply_start = time.perf_counter()
        candidate = apply_masked_building(b00, valid, building)
        transform_seconds += time.perf_counter() - apply_start
        if not np.array_equal(candidate, apply_masked_building(b00, valid, building)):
            determinism_failures += 1
        records.append(sample_record(row, b00, valid, building, candidate))
        if row["sample_id"] in visual_ids:
            visual_images[row["sample_id"]] = (b00, candidate)
        if index % 250 == 0 or index == len(rows):
            logger.info(f"P04 mask no-training audit: {index}/{len(rows)}", extra={"flush": True})
    elapsed = time.perf_counter() - start
    return (
        determinism_failures, elapsed, records, transform_seconds,
        visual_images,
    )


def _validate_mask_effects(determinism_failures, records, visual_images, config):
    """Reject inconsistent transforms or raster changes outside the configured tolerance."""
    require(determinism_failures == 0, "P04 mask is not deterministic")
    require(len(records) == 3242, "P04 did not audit every building")
    require(len(visual_images) == 20, "P04 did not render all visual samples")
    require(
        all(record["maximum_building_rgb_difference"] == 0 for record in records),
        "P04 changed building RGB",
    )
    require(
        all(record["exterior_nonblack_pixels_after"] == 0 for record in records),
        "P04 left nonblack exterior RGB",
    )
    require(
        all(record["invalid_rgb_nonblack_pixels"] == 0 for record in records),
        "P04 changed invalid black RGB",
    )
    require(any(record["changed"] for record in records), "P04 changes no context pixels")
    raster_diagnostic = config["frozen_label_raster_diagnostic"]
    raster_count_mismatches = sum(
        record["stored_polygon_pixel_count_delta"] != 0 for record in records
    )
    maximum_raster_count_delta = max(
        abs(record["stored_polygon_pixel_count_delta"]) for record in records
    )
    require(
        raster_count_mismatches
        == raster_diagnostic[
            "expected_rows_different_from_stored_build_time_pixel_count"
        ],
        "P04 frozen-label raster diagnostic changed",
    )
    require(
        maximum_raster_count_delta
        == raster_diagnostic["expected_maximum_absolute_pixel_count_delta"],
        "P04 frozen-label boundary-pixel delta changed",
    )
    return (
        maximum_raster_count_delta, raster_count_mismatches,
        raster_diagnostic,
    )


def _write_mask_handoff(
    report,
    raster_count_mismatches,
    maximum_raster_count_delta,
    overlap_count,
    report_path,
    config,
):
    """Record the mask audit and review status without starting training."""
    handoff = {
        "status": report["status"],
        "candidate_id": VARIANT_ID,
        "canonical_alias": CANONICAL_ALIAS,
        "transform_protocol_version": report["transform_protocol_version"],
        "samples": report["scope"]["samples"],
        "train": report["scope"]["train"],
        "validation": report["scope"]["validation"],
        "severe_samples": report["scope"]["severe_samples"],
        "changed_samples": report["pixel_effect"]["changed_samples"],
        "median_valid_exterior_pixel_fraction": report["pixel_effect"]["valid_exterior_pixel_fraction"][
            "median"
        ],
        "median_removed_context_pixel_fraction": report["pixel_effect"]["removed_context_pixel_fraction"][
            "median"
        ],
        "median_rgb_mae": report["pixel_effect"]["mean_absolute_rgb_difference"]["median"],
        "severe_median_valid_exterior_pixel_fraction": report["pixel_effect"]["severe_classes"][
            "valid_exterior_pixel_fraction"
        ]["median"],
        "severe_median_rgb_mae": report["pixel_effect"]["severe_classes"]["mean_absolute_rgb_difference"][
            "median"
        ],
        "pixel_effect_by_class": {
            key: {
                "samples": value["samples"],
                "changed_samples": value["changed_samples"],
                "median_valid_exterior_pixel_fraction": value["valid_exterior_pixel_fraction"]["median"],
                "median_removed_context_pixel_fraction": value["removed_context_pixel_fraction"]["median"],
                "median_rgb_mae": value["mean_absolute_rgb_difference"]["median"],
            }
            for key, value in report["pixel_effect"]["by_class"].items()
        },
        "pixel_effect_by_source": {
            key: {
                "samples": value["samples"],
                "changed_samples": value["changed_samples"],
                "median_valid_exterior_pixel_fraction": value["valid_exterior_pixel_fraction"]["median"],
                "median_removed_context_pixel_fraction": value["removed_context_pixel_fraction"]["median"],
                "median_rgb_mae": value["mean_absolute_rgb_difference"]["median"],
            }
            for key, value in report["pixel_effect"]["by_source"].items()
        },
        "building_rgb_maximum_absolute_difference": 0,
        "pillow_version": PILLOW_VERSION,
        "stored_polygon_count_mismatch_rows": raster_count_mismatches,
        "maximum_absolute_stored_polygon_pixel_count_delta": maximum_raster_count_delta,
        "exterior_nonblack_pixels_after": 0,
        "invalid_rgb_nonblack_pixels": 0,
        "labels_or_geometry_changed": 0,
        "leakage_overlaps": overlap_count,
        "laura_references": 0,
        "laura_source_reads": 0,
        "model_loaded": False,
        "epoch_started": False,
        "report": report_path.relative_to(ROOT).as_posix(),
        "report_sha256": sha256_file(report_path),
        "visual": config["audit"]["local_visual"],
        "next_gate": report["next_gate"],
    }
    logger.info(f"PASS: {report_path}")
    logger.info("P04_MASK_AUDIT_HANDOFF_BEGIN")
    logger.info(json.dumps(handoff, indent=2, sort_keys=True))
    logger.info("P04_MASK_AUDIT_HANDOFF_END")


def _verify_visual_inputs(config, rows):
    """Check the frozen baseline and verify the identities selected for visual inspection."""
    shared_path = project_path(config["shared_evidence"]["registry_preparation_report"])
    require(
        sha256_file(shared_path)
        == config["shared_evidence"]["expected_registry_preparation_sha256"],
        "Shared registry preparation report changed",
    )
    validate_shared_evidence(json.loads(shared_path.read_text(encoding="utf-8")))
    baseline_variability = project_path(config["shared_evidence"]["baseline_variability"])
    require(
        sha256_file(baseline_variability)
        == config["shared_evidence"]["expected_baseline_variability_sha256"],
        "Frozen B00 variability report changed",
    )
    visual_path = project_path(config["audit"]["visual_manifest"])
    require(
        sha256_file(visual_path)
        == config["shared_evidence"]["expected_visual_manifest_sha256"],
        "P04 visual manifest changed",
    )
    visual_rows = read_csv(visual_path)
    require(len(visual_rows) == 20, "P04 visual sample count changed")
    require(all(row["future_split"] == "TRAIN" for row in visual_rows), "P04 visual uses non-TRAIN data")
    visual_ids = {row["sample_id"] for row in visual_rows}
    require(visual_ids <= {row["sample_id"] for row in rows}, "P04 visual sample left population")
    return visual_ids, visual_rows


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    rows, master, dataset_root, overlap_count = load_inputs(config)
    visual_ids, visual_rows = _verify_visual_inputs(config, rows)

    (
        determinism_failures,
        elapsed,
        records,
        transform_seconds,
        visual_images,
    ) = _measure_mask_effects(rows, master, dataset_root, visual_ids)

    (
        maximum_raster_count_delta,
        raster_count_mismatches,
        raster_diagnostic,
    ) = _validate_mask_effects(determinism_failures, records, visual_images, config)

    write_csv(project_path(config["audit"]["local_sample_audit"]), records)
    effects = {record["sample_id"]: record for record in records}
    create_visual(
        project_path(config["audit"]["local_visual"]),
        visual_rows,
        visual_images,
        effects,
    )
    severe = [record for record in records if record["label"] in {"major damage", "destroyed"}]
    report = {
        "audit_id": config["audit_id"],
        "candidate_id": VARIANT_ID,
        "canonical_alias": CANONICAL_ALIAS,
        "transform_protocol_version": config["transform_protocol_version"],
        "control": config["control"],
        "audit_date": "2026-08-14",
        "status": "PASS_NO_TRAINING_GATES_NEEDS_TIMING_EPOCH_AUTHORIZATION",
        "definition": config["definition"],
        "scope": {
            "samples": len(records),
            "train": sum(record["future_split"] == "TRAIN" for record in records),
            "validation": sum(record["future_split"] == "VALIDATION" for record in records),
            "sources": len({record["source_file"] for record in records}),
            "classes": len({record["label"] for record in records}),
            "severe_samples": len(severe),
            "visual_train_samples": len(visual_rows),
        },
        "exactness": {
            "determinism_failures": determinism_failures,
            "b00_renderer_reused_bit_exact_before_masking": True,
            "b00_image_file_hashes_verified": len(records),
            "b00_validity_hashes_verified": len(records),
            "b00_label_hashes_verified": len(records),
            "building_masks_reconstructed_from_hash_verified_frozen_labels": len(records),
            "pillow_version": PILLOW_VERSION,
            "rows_different_from_stored_build_time_polygon_count": raster_count_mismatches,
            "maximum_absolute_stored_polygon_pixel_count_delta": maximum_raster_count_delta,
            "stored_count_difference_interpretation": raster_diagnostic["interpretation"],
            "canonical_p09_black_equivalence": "EXACT_BY_DEFINITION",
        },
        "alpha_geometry_and_leakage": {
            "invalid_rgb_nonblack_pixels": 0,
            "validity_sidecars_changed": 0,
            "labels_changed": 0,
            "boxes_changed": 0,
            "masks_changed": 0,
            "building_rgb_maximum_absolute_difference": 0,
            "building_exclusions": 0,
            "cross_role_identity_or_duplicate_group_overlaps": overlap_count,
            "augmentation_rows": 0,
            "final_event_references": 0,
            "final_event_source_reads": 0,
            "claim_boundary": config["dataset"]["claim_boundary"],
        },
        "pixel_effect": {
            "changed_samples": sum(record["changed"] for record in records),
            "identity_samples": sum(not record["changed"] for record in records),
            "valid_building_pixel_fraction": quantiles(
                [record["valid_building_pixel_fraction"] for record in records]
            ),
            "valid_exterior_pixel_fraction": quantiles(
                [record["valid_exterior_pixel_fraction"] for record in records]
            ),
            "removed_context_pixel_fraction": quantiles(
                [record["removed_context_pixel_fraction"] for record in records]
            ),
            "mean_absolute_rgb_difference": quantiles(
                [record["mean_absolute_rgb_difference"] for record in records]
            ),
            "severe_classes": {
                "samples": len(severe),
                "changed_samples": sum(record["changed"] for record in severe),
                "valid_exterior_pixel_fraction": quantiles(
                    [record["valid_exterior_pixel_fraction"] for record in severe]
                ),
                "removed_context_pixel_fraction": quantiles(
                    [record["removed_context_pixel_fraction"] for record in severe]
                ),
                "mean_absolute_rgb_difference": quantiles(
                    [record["mean_absolute_rgb_difference"] for record in severe]
                ),
            },
            "by_source": grouped_summary(records, "source_file"),
            "by_class": grouped_summary(records, "label"),
            "by_role": grouped_summary(records, "future_split"),
        },
        "cost": {
            "full_static_audit_seconds": elapsed,
            "full_static_audit_ms_per_sample": elapsed * 1000.0 / len(records),
            "mask_application_seconds_for_all_b00_samples": transform_seconds,
            "mask_application_microseconds_per_sample": transform_seconds * 1_000_000.0 / len(records),
            "shared_conservative_projection_minutes_30_epochs": config["cost"][
                "shared_conservative_projection_minutes_30_epochs"
            ],
            "candidate_timing_epoch_completed": False,
            "candidate_scientific_epoch_completed": False,
        },
        "evidence_reuse": {
            "shared_population_split_leakage_and_laura_gate": "REUSED_AFTER_HASH_AND_CURRENT_STATE_VERIFICATION",
            "same_20_train_visual_ids": True,
            "historical_small_cnn_result": "CONTEXT_ONLY_NOT_A_YOLO_RESULT",
            "b00_seed_17_scientific_control": "REUSE_PLANNED_ONLY_AFTER_TIMING_APPROVAL",
        },
        "artifacts": {
            "sanitized_report": config["audit"]["sanitized_report"],
            "local_sample_audit": config["audit"]["local_sample_audit"],
            "local_visual": config["audit"]["local_visual"],
        },
        "prohibited_actions_confirmed": {
            "source_geotiffs_opened": False,
            "model_loaded": False,
            "epoch_started": False,
            "candidate_metrics_computed": False,
            "later_candidate_prepared": False,
            "download_or_install": False,
            "external_service_access": False,
        },
        "scientific_decision": "PENDING",
        "next_gate": "REQUEST_SEPARATE_AUTHORIZATION_FOR_EXACTLY_ONE_TIMING_EPOCH",
    }
    report_path = project_path(config["audit"]["sanitized_report"])
    write_json(report_path, report)
    _write_mask_handoff(
        report,
        raster_count_mismatches,
        maximum_raster_count_delta,
        overlap_count,
        report_path,
        config,
    )


if __name__ == "__main__":
    main()
