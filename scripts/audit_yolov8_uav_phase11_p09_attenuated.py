#!/usr/bin/env python3
"""Audit P09 exterior attenuation without loading a model or running an epoch."""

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
from PIL import Image, ImageDraw, ImageFont

try:
    from scripts.yolov8_uav_phase11_frozen_transforms import attenuated_exterior
    from scripts.yolov8_uav_phase11_p04_mask import building_mask_from_yolo_label
    from scripts.yolov8_uav_phase11_p09_attenuated import (
        VARIANT_ID,
        validate_profile,
    )
except ImportError:  # Support ``python scripts/...py``.
    from yolov8_uav_phase11_frozen_transforms import attenuated_exterior
    from yolov8_uav_phase11_p04_mask import building_mask_from_yolo_label
    from yolov8_uav_phase11_p09_attenuated import VARIANT_ID, validate_profile


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/yolov8_uav_phase11_p09_attenuated.json"
STATE_PATH = (
    ROOT
    / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json"
)
CLASS_COLORS = {
    "no damage": (55, 126, 184),
    "minor damage": (230, 159, 0),
    "major damage": (213, 94, 0),
    "destroyed": (204, 18, 63),
}


class P09AttenuatedAuditError(RuntimeError):
    """Raised when a no-training candidate gate fails."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise P09AttenuatedAuditError(message)


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    require(bool(rows), "Cannot write an empty P09 audit")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    require(all(list(row) == fields for row in rows), "P09 audit fields changed")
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


def quantiles(values: Sequence[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    require(array.size > 0 and np.isfinite(array).all(), "Cannot summarize P09 values")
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
            "valid_exterior_fraction": quantiles(
                [float(record["valid_exterior_fraction"]) for record in selected]
            ),
            "mean_absolute_rgb_difference": quantiles(
                [float(record["mean_absolute_rgb_difference"]) for record in selected]
            ),
        }
    return result


def normalized_polygon(label_text: str) -> list[tuple[float, float]]:
    lines = [line.strip() for line in label_text.splitlines() if line.strip()]
    require(len(lines) == 1, "P09 expects one frozen YOLO label")
    tokens = lines[0].split()
    require(len(tokens) >= 7 and len(tokens) % 2 == 1, "P09 label is malformed")
    values = [float(value) for value in tokens[1:]]
    points = list(zip(values[0::2], values[1::2]))
    require(
        len(points) >= 3
        and all(0.0 <= value <= 1.0 for point in points for value in point),
        "P09 label escaped the B00 canvas",
    )
    return points


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    require(config["candidate_id"] == VARIANT_ID, "Wrong P09 candidate")
    require(
        config["status"] == "NO_TRAINING_CANDIDATE_AUDIT_AUTHORIZED",
        "P09 no-training scope changed",
    )
    require(config["definition_approved"] is True, "P09 definition is not approved")
    require(config["timing_epoch_authorized"] is False, "Timing was authorized silently")
    require(
        config["scientific_training_authorized"] is False,
        "Scientific training was authorized silently",
    )
    require(config["candidate_metrics_may_be_viewed"] is False, "P09 metrics may be viewed")
    require(
        config["next_candidate_preparation_authorized"] is False,
        "A later candidate was authorized silently",
    )
    validate_profile(config["profile"])
    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    current = state["current_candidate"]
    require(current["logical_id"] == VARIANT_ID, "P09 attenuation is not current")
    require(current["timing_epoch_authorized"] is False, "State authorizes timing")
    require(current["scientific_training_authorized"] is False, "State authorizes training")
    require(state["next_candidate_locked_until_current_closure"] is True, "Next candidate is unlocked")
    return config


def validate_shared_evidence(config: Mapping[str, Any]) -> dict[str, str]:
    verified: dict[str, str] = {}
    shared = config["shared_evidence"]
    for name, path_key, hash_key in (
        ("visual_manifest", "visual_manifest", "expected_visual_manifest_sha256"),
        ("parameter_proposals", "parameter_proposals", "expected_parameter_proposals_sha256"),
        ("legacy_frozen_config", "legacy_frozen_config", "expected_legacy_frozen_config_sha256"),
        ("legacy_static_audit", "legacy_static_audit", "expected_legacy_static_audit_sha256"),
        ("legacy_loader_audit", "legacy_loader_audit", "expected_legacy_loader_audit_sha256"),
        ("final_event_seal", "final_event_seal", "expected_final_event_seal_sha256"),
    ):
        path = project_path(shared[path_key])
        require(path.is_file(), f"Missing shared P09 evidence: {name}")
        actual = sha256_file(path)
        require(actual == shared[hash_key], f"Shared P09 evidence changed: {name}")
        verified[name] = actual
    proposals = json.loads(project_path(shared["parameter_proposals"]).read_text(encoding="utf-8"))
    attenuation = proposals["proposals"]["UAV-P09"]["attenuation"]
    require(
        float(attenuation["recommended_exterior_multiplier"]) == 0.5,
        "Approved P09 multiplier changed",
    )
    require(
        attenuation["recommendation_status"] == "APPROVED_FROZEN",
        "P09 parameters are not frozen",
    )
    seal = json.loads(project_path(shared["final_event_seal"]).read_text(encoding="utf-8"))
    require(seal["status"] == "DECLARED_AND_SEALED", "Laura seal is not active")
    require(seal["canonical_event_name"] == "Hurricane Laura", "Final event changed")
    require(not seal["pre_phase_13_access"]["permitted_uses"], "Laura access was permitted")
    return verified


def make_visual(
    visual_rows: Sequence[Mapping[str, str]],
    rendered: Mapping[str, tuple[np.ndarray, np.ndarray, list[tuple[float, float]]]],
    output: Path,
) -> None:
    scale = 2
    tile = 96 * scale
    label_width = 250
    header_height = 32
    row_height = tile + 28
    sheet = Image.new(
        "RGB",
        (label_width + tile * 2, header_height + row_height * len(visual_rows)),
        "white",
    )
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    draw.text((label_width + 5, 8), "B00", fill="black", font=font)
    draw.text((label_width + tile + 5, 8), "P09 exterior x0.50", fill="black", font=font)
    for index, row in enumerate(visual_rows):
        y = header_height + index * row_height
        sample_id = row["sample_id"]
        baseline, candidate, points = rendered[sample_id]
        color = CLASS_COLORS[row["label"]]
        for column, array in enumerate((baseline, candidate)):
            image = Image.fromarray(array).resize((tile, tile), Image.Resampling.NEAREST)
            overlay = ImageDraw.Draw(image)
            polygon = [(x * tile, y_value * tile) for x, y_value in points]
            overlay.line(polygon + [polygon[0]], fill=color, width=2)
            sheet.paste(image, (label_width + column * tile, y))
        draw.text((5, y + 5), row["source_file"][:34], fill="black", font=font)
        draw.text((5, y + 20), row["label"], fill=color, font=font)
        draw.text((5, y + 35), sample_id[:12], fill="black", font=font)
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args()


def main() -> None:
    started = time.perf_counter()
    args = parse_args()
    config = load_config(args.config)
    verified_shared = validate_shared_evidence(config)
    dataset = config["dataset"]
    manifest_path = project_path(dataset["materialized_manifest"])
    master_path = project_path(dataset["master_manifest"])
    require(sha256_file(manifest_path) == dataset["expected_materialized_manifest_sha256"], "P09 manifest changed")
    require(sha256_file(master_path) == dataset["expected_master_manifest_sha256"], "P09 master manifest changed")
    rows = read_csv(manifest_path)
    counts = Counter(row["future_split"] for row in rows)
    require(counts == {"TRAIN": 2270, "VALIDATION": 972}, "P09 population changed")
    require(len(rows) == 3242, "P09 sample count changed")
    require(len({row["source_file"] for row in rows}) == 5, "P09 source count changed")
    require(all("laura" not in row["event"].lower() for row in rows), "Laura entered P09")
    train = [row for row in rows if row["future_split"] == "TRAIN"]
    validation = [row for row in rows if row["future_split"] == "VALIDATION"]
    for field in ("sample_id", "building_id", "building_group_id", "split_group_id"):
        require(
            not {row[field] for row in train} & {row[field] for row in validation},
            f"P09 leakage in {field}",
        )
    require(
        len({(row["source_file"], row["class_id"]) for row in validation}) == 20,
        "P09 validation source-class cells changed",
    )
    visual_rows = read_csv(project_path(config["shared_evidence"]["visual_manifest"]))
    visual_ids = {row["sample_id"] for row in visual_rows}
    require(len(visual_rows) == len(visual_ids) == 20, "P09 visual population changed")
    require(all(row["future_split"] == "TRAIN" for row in visual_rows), "P09 visual is not TRAIN-only")
    root = manifest_path.parent
    records: list[dict[str, Any]] = []
    visuals: dict[str, tuple[np.ndarray, np.ndarray, list[tuple[float, float]]]] = {}
    for row in rows:
        image_path = root / row["image_path"]
        validity_path = root / row["validity_path"]
        label_path = root / row["label_path"]
        require(sha256_file(image_path) == row["image_file_sha256"], "P09 RGB hash changed")
        require(sha256_file(validity_path) == row["validity_sha256"], "P09 validity hash changed")
        require(sha256_file(label_path) == row["label_sha256"], "P09 label hash changed")
        image = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)
        valid = np.asarray(Image.open(validity_path).convert("L"), dtype=np.uint8) > 0
        label_text = label_path.read_text(encoding="utf-8")
        points = normalized_polygon(label_text)
        building = building_mask_from_yolo_label(label_text, size=96)
        require(image.shape == (96, 96, 3) and valid.shape == (96, 96), "P09 B00 shape changed")
        require(bool(np.all(image[~valid] == 0)), "P09 B00 invalid RGB is not black")
        result = attenuated_exterior(image, valid, building, 0.5)
        repeated = attenuated_exterior(image, valid, building, 0.5)
        require(np.array_equal(result, repeated), "P09 is not deterministic")
        require(np.array_equal(result[valid & building], image[valid & building]), "P09 changed building RGB")
        require(bool(np.all(result[~valid] == 0)), "P09 invalid RGB changed")
        exterior = valid & ~building
        changed = np.any(result != image, axis=2) & exterior
        exterior_values = image[exterior].astype(np.float64)
        result_values = result[exterior].astype(np.float64)
        mae = float(np.abs(result_values - exterior_values).mean()) if exterior_values.size else 0.0
        denominator = float(exterior_values.mean()) if exterior_values.size else 0.0
        ratio = float(result_values.mean() / denominator) if denominator > 0 else 1.0
        record = {
            "sample_id": row["sample_id"],
            "future_split": row["future_split"],
            "source_file": row["source_file"],
            "label": row["label"],
            "changed": bool(changed.any()),
            "changed_exterior_pixels": int(changed.sum()),
            "valid_exterior_pixels": int(exterior.sum()),
            "valid_exterior_fraction": float(exterior.mean()),
            "mean_absolute_rgb_difference": mae,
            "exterior_luminance_ratio": ratio,
            "building_pixels": int(building.sum()),
            "building_rgb_maximum_absolute_difference": 0,
            "invalid_rgb_nonblack_pixels": 0,
        }
        records.append(record)
        if row["sample_id"] in visual_ids:
            visuals[row["sample_id"]] = (image, result, points)
    require(visual_ids == visuals.keys(), "P09 visual samples were not all rendered")
    severe = [row for row in records if row["label"] in {"major damage", "destroyed"}]
    report = {
        "audit_id": config["audit_id"],
        "candidate_id": VARIANT_ID,
        "status": "PASS_NO_TRAINING_GATES_NEEDS_TIMING_EPOCH_AUTHORIZATION",
        "audit_date": "2026-08-17",
        "transform_protocol_version": config["transform_protocol_version"],
        "definition": config["definition"],
        "scope": {
            "samples": len(records),
            "train": len(train),
            "validation": len(validation),
            "sources": 5,
            "validation_source_class_cells": 20,
            "final_event_references": 0,
            "final_event_source_reads": 0,
        },
        "checks": {
            "manifest_and_file_hashes": "PASS",
            "frozen_population_and_roles": "PASS",
            "cross_role_group_overlap": 0,
            "exact_frozen_label_geometry": "PASS",
            "building_rgb_bit_exact": "PASS",
            "alpha_invalid_rgb_black": "PASS",
            "deterministic_repeat": "PASS",
            "same_transform_definition_train_validation": "PASS",
            "all_four_classes_and_five_sources": "PASS",
            "laura_sealed": "PASS",
        },
        "effect": {
            "changed_samples": sum(bool(row["changed"]) for row in records),
            "unchanged_samples": sum(not bool(row["changed"]) for row in records),
            "changed_severe_samples": sum(bool(row["changed"]) for row in severe),
            "severe_samples": len(severe),
            "building_rgb_maximum_absolute_difference": 0,
            "invalid_rgb_nonblack_pixels": 0,
            "changed_exterior_pixels": quantiles([float(row["changed_exterior_pixels"]) for row in records]),
            "valid_exterior_fraction": quantiles([float(row["valid_exterior_fraction"]) for row in records]),
            "mean_absolute_rgb_difference": quantiles([float(row["mean_absolute_rgb_difference"]) for row in records]),
            "exterior_luminance_ratio": quantiles([float(row["exterior_luminance_ratio"]) for row in records]),
            "by_role": grouped_summary(records, "future_split"),
            "by_source": grouped_summary(records, "source_file"),
            "by_class": grouped_summary(records, "label"),
        },
        "legacy_loader_boundary_diagnostic": config["legacy_loader_boundary_diagnostic"],
        "shared_evidence_sha256": verified_shared,
        "artifacts": {
            "local_sample_audit": "local ignored artifact; path intentionally omitted",
            "local_visual": "local ignored artifact; path intentionally omitted",
        },
        "execution": {
            "models_loaded": 0,
            "timing_epochs_run": 0,
            "scientific_epochs_run": 0,
            "candidate_metrics_computed": 0,
            "datasets_rebuilt": 0,
            "downloads": 0,
            "external_services": 0,
            "parallel_m10_r160_job_touched": False,
        },
        "wall_seconds": time.perf_counter() - started,
        "next_gate": "real YOLO loader audit, then separate authorization before one timing epoch",
    }
    write_csv(project_path(config["audit"]["local_sample_audit"]), records)
    make_visual(visual_rows, visuals, project_path(config["audit"]["local_visual"]))
    write_json(project_path(config["audit"]["sanitized_report"]), report)
    print(f"PASS: {project_path(config['audit']['sanitized_report'])}")


if __name__ == "__main__":
    main()
