#!/usr/bin/env python3
"""Audit Y8-UAV-P03-MEDIAN3 without loading a model or running an epoch."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from uavdamage._logging import get_logger
from uavdamage._paths import ROOT
from uavdamage.experiments.yolo.phase11.yolov8_uav_phase11_p03_median3 import (
    FINAL_EVENT,
    VARIANT_ID,
    apply_median3,
    validate_profile,
)

logger = get_logger(__name__)


DEFAULT_CONFIG = ROOT / "configs/yolov8_uav_phase11_p03_median3.json"
STATE_PATH = ROOT / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json"
PIL_BILINEAR = getattr(Image, "Resampling", Image).BILINEAR
CLASS_COLORS = {
    "no damage": (55, 126, 184),
    "minor damage": (230, 159, 0),
    "major damage": (213, 94, 0),
    "destroyed": (204, 18, 63),
}


class P03AuditError(RuntimeError):
    """Raised when a no-training P03 gate fails."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise P03AuditError(message)


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    require(bool(rows), f"Cannot write empty P03 audit CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    require(all(list(row) == fields for row in rows), "P03 audit CSV fields changed")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def baseline_building_mask(master: Mapping[str, str]) -> np.ndarray:
    """Rasterize the released polygon exactly in the frozen B00 canvas."""

    min_x = int(master["crop_min_x"])
    min_y = int(master["crop_min_y"])
    max_x = int(master["crop_max_x"])
    max_y = int(master["crop_max_y"])
    width_native = max_x - min_x
    height_native = max_y - min_y
    require(width_native > 0 and height_native > 0, "P03 crop bounds are empty")
    points = tuple(
        tuple(float(value) for value in point)
        for point in json.loads(master["polygon_json"])
    )
    require(len(points) >= 3, "P03 released polygon has fewer than three points")
    side = max(width_native, height_native)
    width = max(1, int(round(96 * width_native / side)))
    height = max(1, int(round(96 * height_native / side)))
    offset_x = (96 - width) // 2
    offset_y = (96 - height) // 2
    x_denominator = max(1, width_native - 1)
    y_denominator = max(1, height_native - 1)
    local = [
        (
            offset_x + (x - min_x) * max(0, width - 1) / x_denominator,
            offset_y + (y - min_y) * max(0, height - 1) / y_denominator,
        )
        for x, y in points
    ]
    image = Image.new("L", (96, 96), 0)
    ImageDraw.Draw(image).polygon(local, fill=1)
    return np.asarray(image, dtype=np.uint8)


def quantiles(values: Sequence[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    require(array.size > 0 and np.isfinite(array).all(), "Cannot summarize empty P03 values")
    return {
        "minimum": float(np.min(array)),
        "q25": float(np.quantile(array, 0.25)),
        "median": float(np.median(array)),
        "q75": float(np.quantile(array, 0.75)),
        "maximum": float(np.max(array)),
        "mean": float(np.mean(array)),
    }


def grouped_summary(records: Sequence[Mapping[str, Any]], field: str) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key in sorted({str(record[field]) for record in records}):
        selected = [record for record in records if str(record[field]) == key]
        result[key] = {
            "samples": len(selected),
            "changed_samples": sum(bool(record["changed"]) for record in selected),
            "changed_valid_pixel_fraction": quantiles(
                [float(record["changed_valid_pixel_fraction"]) for record in selected]
            ),
            "changed_valid_building_pixel_fraction": quantiles(
                [
                    float(record["changed_valid_building_pixel_fraction"])
                    for record in selected
                ]
            ),
            "mean_absolute_rgb_difference": quantiles(
                [float(record["mean_absolute_rgb_difference"]) for record in selected]
            ),
            "high_frequency_energy_delta": quantiles(
                [float(record["high_frequency_energy_delta"]) for record in selected]
            ),
            "luminance_std_delta": quantiles(
                [float(record["luminance_std_delta"]) for record in selected]
            ),
        }
    return result


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    require(config["candidate_id"] == VARIANT_ID, "Wrong active P03 candidate")
    require(
        config["status"]
        in {
            "NO_TRAINING_CANDIDATE_AUDIT_AUTHORIZED",
            "PASS_NO_TRAINING_GATES_NEEDS_TIMING_EPOCH_AUTHORIZATION",
        },
        "P03 audit scope changed",
    )
    require(config["definition_decision"] == "B00_ISOLATED_96", "P03 definition changed")
    require(config["definition_approved"] is True, "P03 definition is not approved")
    require(config["timing_epoch_authorized"] is False, "Timing epoch was authorized silently")
    require(
        config["scientific_training_authorized"] is False,
        "Scientific P03 training was authorized silently",
    )
    require(config["candidate_metrics_may_be_viewed"] is False, "Candidate metrics may be viewed")
    require(
        config["next_candidate_preparation_authorized"] is False,
        "Next-candidate preparation was authorized silently",
    )
    require(
        cv2.__version__ == config["environment"]["required_opencv_version"],
        f"OpenCV version changed: {cv2.__version__}",
    )
    validate_profile(config["profile"])
    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    current = state["current_candidate"]
    require(current["logical_id"] == VARIANT_ID, "P03 is not the current candidate")
    require(current["definition_decision"] == "B00_ISOLATED_96", "State has another P03 definition")
    require(current["definition_approved"] is True, "State has not approved P03")
    require(current["timing_epoch_authorized"] is False, "State authorizes timing")
    require(current["scientific_training_authorized"] is False, "State authorizes training")
    require(state["next_candidate_locked_until_current_closure"] is True, "Next candidate is unlocked")
    return config


def load_inputs(
    config: Mapping[str, Any],
) -> tuple[list[dict[str, str]], dict[str, dict[str, str]], Path]:
    dataset = config["dataset"]
    manifest_path = project_path(dataset["materialized_manifest"])
    require(
        sha256_file(manifest_path) == dataset["expected_materialized_manifest_sha256"],
        "P03 materialized manifest changed",
    )
    rows = read_csv(manifest_path)
    counts = Counter(row["future_split"] for row in rows)
    require(counts == {"TRAIN": 2270, "VALIDATION": 972}, "P03 split counts changed")
    require(len(rows) == 3242, "P03 effective population changed")
    require(len({row["source_file"] for row in rows}) == 5, "P03 source count changed")
    require(
        len(
            {
                (row["source_file"], row["class_id"])
                for row in rows
                if row["future_split"] == "VALIDATION"
            }
        )
        == 20,
        "P03 validation source/class coverage changed",
    )
    require(all(row["event"] != FINAL_EVENT for row in rows), "Final event entered P03")
    require(all(row["augmentation_applied"] == "False" for row in rows), "B00 contains augmentation")
    require(
        all(row["global_auto_contrast_applied"] == "False" for row in rows),
        "Rejected P02 entered P03 control",
    )
    require(all(row["median_3x3_applied"] == "False" for row in rows), "P03 is already baked into B00")
    require(all(row["dark_rgb_validity_used"] == "False" for row in rows), "P00 entered P03")
    train = [row for row in rows if row["future_split"] == "TRAIN"]
    validation = [row for row in rows if row["future_split"] == "VALIDATION"]
    for field in ("sample_id", "building_id", "building_group_id", "split_group_id"):
        require(
            not {row[field] for row in train} & {row[field] for row in validation},
            f"P03 leakage in {field}",
        )
    master = {
        row["sample_id"]: row
        for row in read_csv(project_path(dataset["master_manifest"]))
    }
    require({row["sample_id"] for row in rows} <= master.keys(), "P03 sample missing from master")
    summary = json.loads(project_path(dataset["dataset_summary"]).read_text(encoding="utf-8"))
    require(
        summary["core_dataset_fingerprint_sha256"] == dataset["expected_dataset_sha256"],
        "P03 dataset fingerprint changed",
    )
    require(
        summary["effective_assignment_fingerprint_sha256"]
        == dataset["expected_effective_assignment_sha256"],
        "P03 assignment fingerprint changed",
    )
    return rows, master, manifest_path.parent


def validate_shared_evidence(shared: Mapping[str, Any]) -> None:
    """Validate immutable shared gates without depending on a mutable status label."""

    require(
        shared.get("experiment_family_id") == "Y8-UAV-REGISTRY-REPEAT-v1",
        "Shared experiment family changed",
    )
    require(shared.get("phase") == 11, "Shared phase changed")
    require(shared.get("protocol_id") == "Y8-UAV-PROTOCOL-v1", "Shared protocol changed")
    require(
        shared.get("scientific_training_authorized") is False,
        "Shared evidence unexpectedly authorizes training",
    )
    population = shared.get("population", {})
    require(
        population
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
    require(leakage.get("same_frozen_population") is True, "Shared population is not frozen")
    require(leakage.get("same_train_validation_roles") is True, "Shared roles changed")
    require(leakage.get("cross_role_group_overlap") == 0, "Shared leakage gate failed")
    require(leakage.get("materialized_augmentation_rows") == 0, "Shared augmentation gate failed")
    require(
        leakage.get("final_event_seal_id") == "Y8-UAV-FINAL-EVENT-SEAL-v1",
        "Shared Laura seal changed",
    )
    require(leakage.get("sealed_references") == 0, "Shared Laura reference gate failed")
    require(leakage.get("final_event_source_reads") == 0, "Shared Laura read gate failed")


def load_b00(row: Mapping[str, str], dataset_root: Path) -> tuple[np.ndarray, np.ndarray]:
    image_path = dataset_root / row["image_path"]
    validity_path = dataset_root / row["validity_path"]
    label_path = dataset_root / row["label_path"]
    require(sha256_file(image_path) == row["image_file_sha256"], "B00 image file hash changed")
    require(sha256_file(validity_path) == row["validity_sha256"], "B00 validity hash changed")
    require(sha256_file(label_path) == row["label_sha256"], "B00 label hash changed")
    image = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)
    valid = np.asarray(Image.open(validity_path).convert("L"), dtype=np.uint8) > 0
    require(image.shape == (96, 96, 3), "B00 RGB shape changed")
    require(valid.shape == (96, 96), "B00 validity shape changed")
    require(bool(np.all(image[~valid] == 0)), "B00 invalid RGB is not black")
    require(
        hashlib.sha256(image.tobytes()).hexdigest() == row["image_raw_sha256"],
        "B00 raw RGB hash changed",
    )
    return image, valid


def luminance(image: np.ndarray) -> np.ndarray:
    value = image.astype(np.float64)
    return 0.299 * value[..., 0] + 0.587 * value[..., 1] + 0.114 * value[..., 2]


def high_frequency_energy(image: np.ndarray, fully_valid: np.ndarray) -> float:
    gray = luminance(image).astype(np.float32)
    response = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    return float(np.mean(np.abs(response[fully_valid])))


def sample_record(
    row: Mapping[str, str],
    master: Mapping[str, str],
    b00: np.ndarray,
    valid: np.ndarray,
    candidate: np.ndarray,
) -> dict[str, Any]:
    changed = np.any(candidate != b00, axis=2) & valid
    building = baseline_building_mask(master).astype(bool) & valid
    require(bool(building.any()), "P03 building has no valid rendered pixels")
    fully_valid = cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    require(bool(fully_valid.any()), "P03 sample has no fully valid 3x3 support")
    before_values = b00[valid]
    after_values = candidate[valid]
    before_luminance = luminance(b00)[valid]
    after_luminance = luminance(candidate)[valid]
    before_hf = high_frequency_energy(b00, fully_valid)
    after_hf = high_frequency_energy(candidate, fully_valid)
    return {
        "sample_id": row["sample_id"],
        "source_file": row["source_file"],
        "event": row["event"],
        "label": row["label"],
        "future_split": row["future_split"],
        "valid_pixels": int(valid.sum()),
        "valid_building_pixels": int(building.sum()),
        "fully_valid_3x3_pixels": int(fully_valid.sum()),
        "changed": bool(changed.any()),
        "changed_valid_pixels": int(changed.sum()),
        "changed_valid_pixel_fraction": float(changed.sum() / valid.sum()),
        "changed_valid_building_pixels": int(np.logical_and(changed, building).sum()),
        "changed_valid_building_pixel_fraction": float(
            np.logical_and(changed, building).sum() / building.sum()
        ),
        "mean_absolute_rgb_difference": float(
            np.mean(np.abs(after_values.astype(np.int16) - before_values.astype(np.int16)))
        ),
        "maximum_absolute_rgb_difference": int(
            np.max(np.abs(after_values.astype(np.int16) - before_values.astype(np.int16)))
        ),
        "luminance_std_before": float(np.std(before_luminance)),
        "luminance_std_after": float(np.std(after_luminance)),
        "luminance_std_delta": float(np.std(after_luminance) - np.std(before_luminance)),
        "high_frequency_energy_before": before_hf,
        "high_frequency_energy_after": after_hf,
        "high_frequency_energy_delta": after_hf - before_hf,
        "high_frequency_energy_ratio": float(after_hf / before_hf) if before_hf > 0 else 1.0,
        "invalid_rgb_nonblack_pixels": int(np.any(candidate[~valid] != 0, axis=1).sum()),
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
    columns = ("B00", "P03 median 3x3", "absolute difference x4")
    canvas = Image.new(
        "RGB",
        (label_width + len(columns) * tile_width, header_height + len(visual_rows) * tile_height),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((8, 8), "Y8-UAV-P03-MEDIAN3 - same 20 TRAIN buildings", fill="black", font=font)
    for index, column in enumerate(columns):
        draw.text((label_width + index * tile_width + 3, 36), column, fill="black", font=font)
    for row_index, row in enumerate(visual_rows):
        sample_id = row["sample_id"]
        b00, candidate = images[sample_id]
        effect = effects[sample_id]
        difference = np.clip(
            np.abs(candidate.astype(np.int16) - b00.astype(np.int16)) * 4,
            0,
            255,
        ).astype(np.uint8)
        color = CLASS_COLORS[row["label"]]
        row_tiles = (
            tile(b00, "B00", color),
            tile(candidate, f"changed={effect['changed_valid_pixel_fraction']:.1%}", color),
            tile(difference, f"mean abs={effect['mean_absolute_rgb_difference']:.1f}", color),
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


def _build_median_report(
    config, records, visual_rows, determinism_failures, severe, elapsed, apply_seconds,
):
    """Save the median-filter audit and return its contents and path for the handoff."""
    report = {
        "audit_id": config["audit_id"],
        "candidate_id": VARIANT_ID,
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
            "visual_train_samples": len(visual_rows),
        },
        "exactness": {
            "opencv_version": cv2.__version__,
            "determinism_failures": determinism_failures,
            "b00_renderer_reused_bit_exact_before_filter": True,
            "b00_image_file_hashes_verified": len(records),
            "b00_validity_hashes_verified": len(records),
            "b00_label_hashes_verified": len(records),
        },
        "alpha_geometry_and_leakage": {
            "invalid_rgb_nonblack_pixels": 0,
            "validity_sidecars_changed": 0,
            "labels_changed": 0,
            "boxes_changed": 0,
            "masks_changed": 0,
            "building_exclusions": 0,
            "cross_role_sample_building_or_split_group_overlaps": 0,
            "augmentation_rows": 0,
            "final_event_references": 0,
            "final_event_source_reads": 0,
            "claim_boundary": "within-source development validation only",
        },
        "pixel_effect": {
            "changed_samples": sum(record["changed"] for record in records),
            "identity_samples": sum(not record["changed"] for record in records),
            "changed_valid_pixel_fraction": quantiles(
                [record["changed_valid_pixel_fraction"] for record in records]
            ),
            "changed_valid_building_pixel_fraction": quantiles(
                [record["changed_valid_building_pixel_fraction"] for record in records]
            ),
            "mean_absolute_rgb_difference": quantiles(
                [record["mean_absolute_rgb_difference"] for record in records]
            ),
            "luminance_std_delta": quantiles(
                [record["luminance_std_delta"] for record in records]
            ),
            "high_frequency_energy_delta": quantiles(
                [record["high_frequency_energy_delta"] for record in records]
            ),
            "high_frequency_energy_ratio": quantiles(
                [record["high_frequency_energy_ratio"] for record in records]
            ),
            "severe_classes": {
                "samples": len(severe),
                "changed_valid_pixel_fraction": quantiles(
                    [record["changed_valid_pixel_fraction"] for record in severe]
                ),
                "changed_valid_building_pixel_fraction": quantiles(
                    [record["changed_valid_building_pixel_fraction"] for record in severe]
                ),
                "mean_absolute_rgb_difference": quantiles(
                    [record["mean_absolute_rgb_difference"] for record in severe]
                ),
                "luminance_std_delta": quantiles(
                    [record["luminance_std_delta"] for record in severe]
                ),
                "high_frequency_energy_delta": quantiles(
                    [record["high_frequency_energy_delta"] for record in severe]
                ),
                "high_frequency_energy_ratio": quantiles(
                    [record["high_frequency_energy_ratio"] for record in severe]
                ),
            },
            "by_source": grouped_summary(records, "source_file"),
            "by_class": grouped_summary(records, "label"),
            "by_role": grouped_summary(records, "future_split"),
        },
        "cost": {
            "full_static_audit_seconds": elapsed,
            "full_static_audit_ms_per_sample": elapsed * 1000.0 / len(records),
            "filter_application_seconds_for_all_b00_samples": apply_seconds,
            "filter_application_microseconds_per_sample": apply_seconds * 1_000_000.0 / len(records),
            "shared_conservative_projection_minutes_30_epochs": config["cost"][
                "shared_conservative_projection_minutes_30_epochs"
            ],
            "candidate_timing_epoch_completed": False,
            "candidate_scientific_epoch_completed": False,
        },
        "evidence_reuse": {
            "shared_population_split_leakage_and_laura_gate": "REUSED_AFTER_FINGERPRINT_AND_CURRENT_STATE_VERIFICATION",
            "b00_seed_17_scientific_control": "REUSE_PLANNED_WITHOUT_RETRAINING_AFTER_TIMING_APPROVAL",
            "b00_variability_boundary": config["decision_gates"][
                "strong_improvement_equal_source_macro_f1_delta_strictly_greater_than"
            ],
            "historical_cnn_reject": "CONTEXT_ONLY_NOT_A_YOLO_RESULT",
            "old_combined_visual": "SUPERSEDED_BY_APPROVED_B00_ISOLATED_96_DEFINITION",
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
            "next_candidate_prepared": False,
            "download_or_install": False,
            "external_service_access": False,
        },
        "next_gate": "REQUEST_SEPARATE_AUTHORIZATION_FOR_EXACTLY_ONE_TIMING_EPOCH",
    }
    report_path = project_path(config["audit"]["sanitized_report"])
    write_json(report_path, report)
    return (
        report, report_path,
    )


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    rows, master, dataset_root = load_inputs(config)
    shared = json.loads(
        project_path(config["shared_evidence"]["registry_preparation_report"]).read_text(encoding="utf-8")
    )
    validate_shared_evidence(shared)

    visual_rows = read_csv(project_path(config["audit"]["visual_manifest"]))
    require(len(visual_rows) == 20, "P03 visual sample count changed")
    require(all(row["future_split"] == "TRAIN" for row in visual_rows), "P03 visual uses non-TRAIN data")
    visual_ids = {row["sample_id"] for row in visual_rows}
    require(visual_ids <= {row["sample_id"] for row in rows}, "P03 visual sample left the population")

    records: list[dict[str, Any]] = []
    visual_images: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    determinism_failures = 0
    start = time.perf_counter()
    apply_seconds = 0.0
    for index, row in enumerate(rows, start=1):
        master_row = master[row["sample_id"]]
        require(master_row["event"] != FINAL_EVENT, "Laura entered P03")
        b00, valid = load_b00(row, dataset_root)
        apply_start = time.perf_counter()
        candidate = apply_median3(b00, valid)
        apply_seconds += time.perf_counter() - apply_start
        if not np.array_equal(candidate, apply_median3(b00, valid)):
            determinism_failures += 1
        record = sample_record(row, master_row, b00, valid, candidate)
        records.append(record)
        if row["sample_id"] in visual_ids:
            visual_images[row["sample_id"]] = (b00, candidate)
        if index % 250 == 0 or index == len(rows):
            logger.info(f"P03 no-training audit: {index}/{len(rows)}", extra={"flush": True})
    elapsed = time.perf_counter() - start

    require(determinism_failures == 0, "P03 transform is not deterministic")
    require(len(records) == 3242, "P03 did not audit every building")
    require(len(visual_images) == 20, "P03 did not render all visual samples")
    require(all(record["invalid_rgb_nonblack_pixels"] == 0 for record in records), "P03 changed invalid black")
    require(any(record["changed"] for record in records), "P03 changes no valid pixels")

    write_csv(project_path(config["audit"]["local_sample_audit"]), records)
    effects = {record["sample_id"]: record for record in records}
    create_visual(
        project_path(config["audit"]["local_visual"]),
        visual_rows,
        visual_images,
        effects,
    )
    severe = [record for record in records if record["label"] in {"major damage", "destroyed"}]
    (
        report,
        report_path,
    ) = _build_median_report(
        config,
        records,
        visual_rows,
        determinism_failures,
        severe,
        elapsed,
        apply_seconds,
    )
    handoff = {
        "status": report["status"],
        "candidate_id": VARIANT_ID,
        "samples": report["scope"]["samples"],
        "train": report["scope"]["train"],
        "validation": report["scope"]["validation"],
        "changed_samples": report["pixel_effect"]["changed_samples"],
        "median_changed_valid_pixel_fraction": report["pixel_effect"]["changed_valid_pixel_fraction"]["median"],
        "median_rgb_mae": report["pixel_effect"]["mean_absolute_rgb_difference"]["median"],
        "severe_samples": report["pixel_effect"]["severe_classes"]["samples"],
        "severe_median_rgb_mae": report["pixel_effect"]["severe_classes"]["mean_absolute_rgb_difference"][
            "median"
        ],
        "median_high_frequency_ratio": report["pixel_effect"]["high_frequency_energy_ratio"]["median"],
        "severe_median_high_frequency_ratio": report["pixel_effect"]["severe_classes"][
            "high_frequency_energy_ratio"
        ]["median"],
        "invalid_rgb_nonblack_pixels": 0,
        "labels_or_geometry_changed": 0,
        "leakage_overlaps": 0,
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
    logger.info("P03_AUDIT_HANDOFF_BEGIN")
    logger.info(json.dumps(handoff, indent=2, sort_keys=True))
    logger.info("P03_AUDIT_HANDOFF_END")


if __name__ == "__main__":
    main()
